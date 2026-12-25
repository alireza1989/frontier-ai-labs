"""Shared helper for the stand-in modules: a function that raises when called."""


def unavailable(name: str):
    def fail(*args, **kwargs):
        raise RuntimeError(
            f"{name} is a stand-in so picotron can be imported without the real package; "
            "picotron's CPU path should never call it (see solution/shims/README.md)"
        )

    fail.__name__ = name.rsplit(".", 1)[-1]
    return fail
