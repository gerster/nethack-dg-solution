"""Public inventory reference mapping."""


def references(agent):
    result = {}

    def walk(items, prefix=None):
        for item in items:
            letter = items.get_letter(item)
            ref = f'{prefix}.{letter}' if prefix else letter
            result[ref] = item
            if getattr(item, 'items', None) is not None:
                walk(item.items, ref)

    walk(agent.inventory.items)
    return result
