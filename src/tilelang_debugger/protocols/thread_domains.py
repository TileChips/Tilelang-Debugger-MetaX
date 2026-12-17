"""Source-coordinate domains shared by emission metadata and validation."""


def description(extents):
    return dict(space='frontend', extents=list(extents),
                lifecycle='all_source_threads', data='selected_source_threads',
                compiler_added_threads='excluded')
