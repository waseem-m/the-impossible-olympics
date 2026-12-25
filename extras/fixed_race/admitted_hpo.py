"""Operational wrapper for the legacy HPO service during a priority campaign."""
from hpo.runner import Campaign, main


def existing_only(self, block, now):
    return False


if __name__ == "__main__":
    Campaign.admits = existing_only
    main()
