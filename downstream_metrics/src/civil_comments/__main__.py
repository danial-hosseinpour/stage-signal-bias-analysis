"""`python -m civil_comments <audit|final-check|freeze|evaluate>`; see README.md."""
import sys
from . import cli

if __name__ == "__main__":
    sys.exit(cli.main())
