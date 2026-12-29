"""Tabletop entry point for the shared native Viewer recorder."""

if __package__:
    from . import record_viewer
else:  # python tools/record_tabletop_viewer.py
    import record_viewer


def main(argv=None):
    record_viewer.main(argv, tabletop=True)


if __name__ == "__main__":
    main()
