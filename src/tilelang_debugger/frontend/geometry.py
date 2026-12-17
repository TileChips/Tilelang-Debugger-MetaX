"""Read source launch domains, including symbolic extents in eager TileLang."""


def block_extents(frame):
    bindings = frame.get_block_bindings()
    result = []
    for i, binding in enumerate(bindings):
        try:
            extent = frame.get_block_extent(i)
        except TypeError:
            # TileLang 0.1.12's public getter calls int() on the extent.
            # Read the same frontend ForFrame without narrowing symbolic IR.
            loop = frame.frames[i]
            if len(loop.vars) != 1 or len(loop.doms) != 1 or not loop.vars[0].same_as(binding) or int(loop.doms[0].min) != 0:
                raise ValueError('unsupported symbolic frontend launch domain')
            extent = loop.doms[0].extent
        result.append(extent)
    return result + [1] * (3 - len(result))
