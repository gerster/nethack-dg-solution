def flatten_items(iterable):
    ret = []
    append = ret.append
    extend = ret.extend
    for item in iterable:
        append(item)
        try:
            content = item.content
        except AttributeError:
            content = None
        if content is not None:
            extend(flatten_items(content))
    return ret


def _merged_text_matches(before, after):
    import re
    def words(text):
        text = re.sub(r'^(?:a|an|the|\d+) ', '', text)
        text = re.sub(r' \((?:at the ready|in quiver|weapon in hands?|being worn)\)', '', text)
        return text.split()
    old, new = words(before), words(after)
    if len(old) != len(new):
        return False
    changed = 0
    for first, second in zip(old, new):
        if first == second:
            continue
        plurals = {first + 's', first + 'es'}
        if first.endswith('y'): plurals.add(first[:-1] + 'ies')
        if first.endswith('f'): plurals.add(first[:-1] + 'ves')
        if first.endswith('fe'): plurals.add(first[:-2] + 'ves')
        if second not in plurals:
            return False
        changed += 1
    return changed <= 1


def find_equivalent_item(item, iterable):
    assert item.text
    candidates = list(iterable)
    for i in candidates:
        assert i.text
        if i.text == item.text:
            return i
    # Taking contents out changes a bag's "containing N items"/"empty"
    # text (objnam.c:1000-1013,1069), not its public bot-assigned identity.
    # Only accept one already checked container sharing both that identity
    # and its tracked content object; never guess by appearance alone.
    if item.is_container() and item.comment:
        containers = [i for i in candidates if i.is_container() and
                      i.comment == item.comment and i.container_id == item.container_id and
                      i.content is item.content]
        if len(containers) == 1:
            return containers[0]
    # Applying a digging tool can wield it (dig.c:968-972), rebuilding its
    # inventory text with a weapon suffix. Accept a unique unchanged public
    # object description/count; never guess between indistinguishable copies.
    fields = ('category', 'glyphs', 'objs', 'status', 'modifier', 'uses', 'monster_id',
              'shop_status', 'price', 'dmg_bonus', 'to_hit_bonus', 'naming', 'comment')
    equipped = [i for i in candidates if i.count == item.count and
                _merged_text_matches(item.text, i.text) and
                all(getattr(i, name, None) == getattr(item, name, None) for name in fields)]
    if len(equipped) == 1:
        return equipped[0]
    # Extraction can merge into a carried stack, changing count and plural text.
    # Use only parsed public attributes, and reject ambiguous matches.
    merged = [i for i in candidates if i.count > item.count and _merged_text_matches(item.text, i.text) and
              all(getattr(i, name, None) == getattr(item, name, None) for name in fields)]
    if len(merged) == 1:
        return merged[0]
    assert 0, (item, iterable)


def check_if_triggered_container_trap(message):
    return ('A cloud of ' in message and ' gas billows from ' in message) or \
           'Suddenly you are frozen in place!' in message or \
           'A tower of flame bursts from ' in message or \
           'You are jolted by a surge of electricity!' in message or \
           'But luckily ' in message
