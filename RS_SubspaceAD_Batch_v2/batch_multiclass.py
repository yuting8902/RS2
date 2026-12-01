#!/usr/bin/env python3
"""Preferred multi-class batch entry point (legacy alias: rs_multiclass.py)."""
from rs_multiclass import main
if __name__ == '__main__':
    import sys
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted; completed results retained',file=sys.stderr)
        sys.exit(130)
    except (OSError,ValueError,RuntimeError,ImportError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        sys.exit(2)
