"""Explicit, bounded public BUC menu transaction; no automatic gameplay hook.

invent.c:3152-3345: verify the category meaning before selecting its accelerator.
Agent.update offers intermediate screens to additional_action_iterator before its
normal SPACE drain. This reader owns that iterator through cancellation/normal input.
"""
import re
import nle.nethack as nh
from .knowledge import buc_category_selector, traditional_buc_selector, observe_buc_rows

_PROMPT = 'What type of object do you want an inventory of?'
_PAGE = re.compile(r'^\((end|\d+ of \d+)\)$')
_PAGE_SUFFIX = re.compile(r'\((?:end|\d+ of \d+)\)\s*$')


def menu_screen_lines(raw_lines):
    """Crop a TTY overlay at its page marker, excluding the map to its left.

    TTY menus are right aligned and can retain map text before their offset.
    Category and item menus can have different widths: derive each screen's
    column independently, never reuse the category menu's column for results.
    An ambiguous marker leaves the screen unnormalized and fails closed.
    """
    markers = [(row, match.start()) for row, line in enumerate(raw_lines)
               if (match := _PAGE_SUFFIX.search(line)) is not None]
    if len(markers) == 1:
        row, column = markers[0]
        return [line[column:].strip() for line in raw_lines[:row + 1]]
    return [line.strip() for line in raw_lines]


def read_public_buc(agent, status, lookup):
    """Run only inside a claimed calm transaction. Return positive receipts only.

    This is deliberately not called from eligibility, scoring or inventory refresh.
    Unknown menus are cancelled, never confirmed by the default SPACE handler.
    Failure to regain normal input raises rather than handing an open prompt back.
    """
    result = []
    initial = agent._observation
    turn = int(initial['blstats'][nh.NLE_BL_TIME])

    def screen():
        obs = agent._observation
        raw_lines = [bytes(row).split(b'\0')[0].decode('latin-1').rstrip()
                     for row in obs['tty_chars']]
        lines = menu_screen_lines(raw_lines)
        markers = [line for line in lines if _PAGE.fullmatch(line)]
        normal = not any(obs['misc']) and not markers and not any(_PROMPT in line for line in lines)
        same_turn = int(obs['blstats'][nh.NLE_BL_TIME]) == turn
        return lines, markers, normal, same_turn

    if not screen()[2]:
        raise RuntimeError('public BUC reader requires normal input')

    def cancel():
        for _ in range(3):
            if screen()[2]:
                return
            yield '\x1b'
        if not screen()[2]:
            raise RuntimeError('public BUC reader could not regain normal input')

    def actions():
        lines, markers, normal, same_turn = screen()
        key = buc_category_selector(lines, status)
        full_menu = key is not None and _PROMPT in lines and markers == ['(end)']
        traditional_key = traditional_buc_selector(lines, status) if not markers else None
        traditional = traditional_key is not None and any(_PROMPT in line for line in lines)
        if traditional:
            key = traditional_key
        if not same_turn or not (full_menu or traditional):
            yield from cancel()
            return
        yield key
        lines, markers, normal, same_turn = screen()
        if not same_turn:
            yield from cancel()
            return
        # PICK_ONE may advance immediately. Confirm only while the verified
        # category menu is still present; never send Enter into the result screen.
        if any(_PROMPT in line for line in lines):
            if not full_menu or buc_category_selector(lines, status) != key:
                yield from cancel()
                return
            yield '\n'
        pages = []
        expected_page = 1
        total_pages = None
        complete = False
        for _ in range(12):
            lines, markers, normal, same_turn = screen()
            if not same_turn or normal or _PROMPT in lines or len(markers) != 1:
                break
            marker = markers[0]
            if marker == '(end)':
                if expected_page != 1:
                    break
                pages.append(lines)
                complete = True
                break
            current, total = map(int, marker[1:-1].split(' of '))
            if current != expected_page or not 1 <= current <= total <= 12:
                break
            if total_pages is not None and total != total_pages:
                break
            total_pages = total
            pages.append(lines)
            if current == total:
                complete = True
                break
            expected_page += 1
            yield ' '
        yield from cancel()
        if complete and screen()[3]:
            result.extend(observe_buc_rows(status, pages, complete=True,
                                          native_turn=turn, lookup=lookup))

    with agent.atom_operation():
        agent.step('I', additional_action_iterator=actions())
    if not screen()[2]:
        raise RuntimeError('public BUC reader returned outside normal input')
    return tuple(result)
