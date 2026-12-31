"""Scientific reporting runs independently of admission and training."""
def run(task,kind,q,pause):
    if kind=='illustrate':
        from .history import illustrate
        return illustrate()
    from .presentation import publish
    return publish(task,kind,q,pause)
