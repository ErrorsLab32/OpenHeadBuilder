"""OpenHeadBuilder extension and standalone solver."""


def register():
    from . import addon

    addon.register()


def unregister():
    from . import addon

    addon.unregister()
