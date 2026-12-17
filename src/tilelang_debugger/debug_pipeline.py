"""One-stop capture, optional offline checks, diagnosis, and report generation."""
import json
from pathlib import Path
import subprocess

from . import analysis, capture, source_capture
from .diagnostics.classify import render_markdown
from .output_analysis import run as output_run
from .reporting import build as report_build
from .reporting import load as report_load
from .reporting import locations as report_locations
from .reporting import render as report_render
from .runtime import maca_fixtures
from .source import load


def _git_info(directory):
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    if not directory.is_dir():
        return None
    try:
        top = subprocess.check_output(
            ['git', '-C', str(directory), 'rev-parse', '--show-toplevel'],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        short = subprocess.check_output(
            ['git', '-C', top, 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        full = subprocess.check_output(
            ['git', '-C', top, 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        branch = subprocess.check_output(
            ['git', '-C', top, 'rev-parse', '--abbrev-ref', 'HEAD'],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        return {'name': Path(top).name, 'branch': branch, 'commit': short, 'full_commit': full}
    except (OSError, subprocess.SubprocessError):
        return None


def operator_repo_info(source_path=None, operator_repo=None):
    """Resolve git commit metadata for the operator repository (e.g. TileOPs-Metax)."""
    if operator_repo:
        info = _git_info(operator_repo)
        if info:
            return info
    if source_path:
        info = _git_info(source_path)
        if info and info['name'].lower().startswith('tileops'):
            return info
    default_tileops = Path('/debugger_yuan/TileOPs-Metax')
    if default_tileops.is_dir():
        info = _git_info(default_tileops)
        if info:
            return info
    if source_path:
        return _git_info(source_path)
    return None


def run_debug(
    driver,
    monitor,
    output,
    *,
    backend='cuda',
    engine='source',
    source_path=None,
    driver_args=(),
    reference=None,
    output_reference=None,
    locate_launch=0,
    locate_target=None,
    locate_all_outputs=False,
    atol=0.0,
    rtol=0.0,
    layout=True,
    ir_provenance=True,
    near_zero=1e-8,
    html=True,
    timeout=240,
    sanitizer=None,
):
    """Run capture, optional analyze/locate, classification, and MD/JSON/HTML output."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('debug output already exists')
    if backend == 'maca' and sanitizer is not None:
        raise ValueError('--sanitizer is not supported on MACA')

    driver_args = list(driver_args)
    use_maca_fixture = backend == 'maca' and (
        engine == 'reviewed' or load(monitor, source_path)[1].get('schema') != 3
    )
    if use_maca_fixture and driver_args:
        raise ValueError('driver arguments are not supported by MACA fixture capture')

    try:
        output.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError('debug output already exists') from exc

    capture_dir = output / 'capture'
    if use_maca_fixture:
        capture_result = maca_fixtures.run(
            driver, monitor, source_path, str(capture_dir), timeout, engine
        )
    elif engine == 'source':
        capture_result = source_capture.run(
            driver,
            monitor,
            str(capture_dir),
            timeout,
            sanitizer,
            source_path=source_path,
            driver_args=driver_args,
            layout=layout,
            ir_provenance=ir_provenance,
            backend=backend,
        )
    else:
        capture_result = capture.run(
            driver, monitor, str(capture_dir), timeout, sanitizer,
            source_path=source_path,
        )

    capture_status = capture_result.get('status')
    analysis_dir = None
    pipeline = {'analysis': {'status': 'not_requested'}, 'locations': {'status': 'not_requested'}}
    if reference is not None:
        if capture_status == 'passed':
            analysis_dir = output / 'analysis'
            result = analysis.analyze(
                str(capture_dir), str(reference), str(analysis_dir)
            )
            pipeline['analysis'] = {
                'status': 'completed',
                'matched': result.get('matched'),
            }
        else:
            pipeline['analysis'] = {
                'status': 'skipped',
                'note': f'Offline reference analysis requires a passed capture; capture status was {capture_status!r}.',
            }

    location_dirs = []
    want_locate = locate_target is not None or output_reference is not None or locate_all_outputs
    if want_locate:
        try:
            targets = []
            if locate_target is not None:
                targets = [locate_target]
            else:
                listing = output_run.list_targets(str(capture_dir), locate_launch)
                catalog = listing.get('targets', []) if isinstance(listing, dict) else list(listing)
                targets = [t['id'] for t in catalog if t['id'].startswith('output:')]
                if not locate_all_outputs:
                    targets = targets[:1]
            if not targets:
                pipeline['locations'] = {
                    'status': 'skipped',
                    'note': f'No output targets found for launch {locate_launch}.',
                }
            else:
                locations_root = output / 'locations'
                locations_root.mkdir()
                for i, target in enumerate(targets):
                    location_dir = str(locations_root / str(i))
                    output_run.locate(
                        str(capture_dir),
                        location_dir,
                        launch=locate_launch,
                        target=target,
                        reference=output_reference if i == 0 else None,
                        atol=atol,
                        rtol=rtol,
                    )
                    location_dirs.append(location_dir)
                pipeline['locations'] = {'status': 'completed', 'targets': targets}
        except (ValueError, KeyError, OSError) as exc:
            location_dirs = []
            pipeline['locations'] = {'status': 'skipped', 'note': str(exc)}

    report_html = None
    if html:
        report_dir = output / 'report'
        report_render.generate(
            str(capture_dir),
            str(report_dir),
            str(analysis_dir) if analysis_dir is not None else None,
            near_zero,
            locations=location_dirs,
        )
        model = json.loads((report_dir / 'report.json').read_text(encoding='utf-8'))
        report_html = str(report_dir / 'report.html')
    else:
        data = report_load.load(capture_dir, analysis_dir)
        data['locations'] = [
            report_locations.load(Path(path), data) for path in location_dirs
        ]
        model = report_build.build(data, near_zero)

    # Keep report/ untouched so report/manifest.json stays verifiable.
    model['pipeline'] = pipeline
    diagnosis = model['diagnosis']
    report_json = output / 'report.json'
    diagnosis_json = output / 'diagnosis.json'
    bug_report_md = output / 'bug-report.md'

    effective_source = (
        source_path
        or (model.get('source') or {}).get('path')
        or (model.get('run') or {}).get('source_path')
        or capture_result.get('source_path')
    )
    repo_info = operator_repo_info(effective_source)
    if repo_info:
        model.setdefault('environment', {})['operator_repo'] = repo_info
    run_id = capture_result.get('run_id') or (model.get('run') or {}).get('run_id')
    artifacts = {
        'capture': str(capture_dir),
        'analysis': str(analysis_dir) if analysis_dir is not None else None,
        'locations': location_dirs,
        'report_json': str(report_json),
        'report_html': report_html,
        'bug_report_md': str(bug_report_md),
    }
    analysis.save(report_json, model)
    analysis.save(diagnosis_json, {
        **diagnosis,
        'run_id': run_id,
        'backend': backend,
        'operator_repo': repo_info,
        'source_path': str(effective_source) if effective_source is not None else None,
        'artifacts': artifacts,
    })
    bug_report_md.write_text(render_markdown(model), encoding='utf-8')

    return {
        'schema': 'tilelang-debug-pipeline-v1',
        'verdict': diagnosis['verdict'],
        'primary_bug': diagnosis['primary_bug'],
        'detected_bugs': diagnosis['detected_bugs'],
        'capture_status': capture_status,
        'numerical_status': capture_result.get('numerical_status'),
        'output': str(output),
        'diagnosis': str(diagnosis_json),
        'bug_report': str(bug_report_md),
        'report_json': str(report_json),
        'report_html': report_html,
    }
