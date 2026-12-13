"""Project attribution messages for command-line workflows."""

ATTRIBUTION = "Written by Xisca Pe."
CREDIT_REQUEST = (
    "If you reuse or adapt this code, please credit Xisca Pe "
    "and cite the project documentation."
)


def print_attribution(component: str = "RADCURE / HECKTOR medical imaging") -> None:
    """Print a concise attribution and reuse-credit reminder to the log."""
    print(f"[{component}] {ATTRIBUTION}")
    print(f"[{component}] {CREDIT_REQUEST}")
