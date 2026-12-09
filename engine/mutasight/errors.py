class InspectionError(Exception):
    """The input cannot be inspected at all (missing, unreadable or unsupported file)."""


class PreviewUnsupportedError(Exception):
    """A preview cannot be produced within the requested limits."""
