"""Apply public-only shadow hooks to the disposable NLE window port."""
from pathlib import Path
BASE = Path(__file__).resolve().parent
path = BASE / '_work/source/win/rl/winrl.cc'
text = path.read_text()
if 'nle_public_request_json' in text:
    raise SystemExit('Already instrumented; refusing duplicate patch')
helper = r'''
// Public UI callback metadata only. No object pointers, glyph IDs or engine state.
#include <cstdlib>
static std::string public_kind = "key", public_prompt, public_choices;
static int public_default = 0;
static bool public_command_pending = false;
extern "C" void nle_public_command_begin() { public_command_pending = true; }
static int public_menu_window = -1, public_menu_page = -1;
extern "C" void nle_public_menu_page(int window, int page) {
    if (window == public_menu_window) public_menu_page = page;
}
static unsigned long long public_sequence = 0;
static std::string public_snapshot;
static std::string public_quote(const std::string &s) {
    std::string out = "\"";
    const char *hex = "0123456789abcdef";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c < 32 || c >= 127) {
            out += "\\u00"; out += hex[c >> 4]; out += hex[c & 15];
        } else out += c;
    }
    return out + "\"";
}
struct PublicPromptScope {
    std::string kind, prompt, choices;
    int def;
    PublicPromptScope(const char *k, const char *p, const char *c, int d)
      : kind(public_kind), prompt(public_prompt), choices(public_choices), def(public_default) {
        public_kind = k; public_prompt = p ? p : "";
        public_choices = c ? c : ""; public_default = d;
    }
    ~PublicPromptScope() {
        public_kind = kind; public_prompt = prompt;
        public_choices = choices; public_default = def;
    }
};
struct PublicMenuScope {
    int previous, previous_page;
    PublicMenuScope(int window) : previous(public_menu_window), previous_page(public_menu_page) { public_menu_window = window; public_menu_page = -1; }
    ~PublicMenuScope() { public_menu_window = previous; public_menu_page = previous_page; }
};
static std::string public_menu_json() {
    std::string rows = "[";
    if (public_menu_window >= 0 && public_menu_window < MAXWIN) {
        struct WinDesc *window = wins[public_menu_window];
        if (window && window->type == NHW_MENU && public_menu_page >= 0 && public_menu_page < window->npages) {
            bool first = true;
            for (tty_menu_item *item = window->plist[public_menu_page]; item != window->plist[public_menu_page + 1]; item = item->next) {
                if (!first) rows += ",";
                first = false;
                rows += "{\"text\":" + public_quote(item->str ? item->str : "")
                    + ",\"selector\":" + std::to_string((unsigned char)item->selector)
                    + ",\"selected\":" + (item->selected ? "true" : "false") + "}";
            }
        }
    }
    return rows + "]";
}
// tty/getline.c:53-57 can flush More inside getlin; active menu pages stay menus.
static void public_request_capture(bool more) {
    if (!std::getenv("NLE_PUBLIC_SHADOW")) return;
    ++public_sequence;
    public_snapshot = "{\"schema\":1,\"sequence\":" + std::to_string(public_sequence)
      + ",\"kind\":" + public_quote(more && (public_kind != "menu" || public_menu_page < 0) ? "more" : (public_command_pending && public_kind == "key" ? "command" : public_kind))
      + ",\"prompt\":" + public_quote(public_prompt)
      + ",\"choices\":" + public_quote(public_choices)
      + ",\"default_key\":" + std::to_string(public_default)
      + ",\"menu_page\":" + std::to_string(public_menu_window >= 0 ? public_menu_page : -1)
      + ",\"menu_rows\":" + public_menu_json() + "}";
    public_command_pending = false;
}
extern "C" const char *nle_public_request_json() { return public_snapshot.c_str(); }
'''
text = text.replace('namespace nethack_rl\n{', helper + '\nnamespace nethack_rl\n{', 1)
needle = '    int i = ((nle_obs *) nle_yield(TRUE))->action;'
assert text.count(needle) == 1
text = text.replace(needle, '    public_request_capture(xwaitingforspace);\n' + needle)
for needle, addition in [
    ('    in_yn_function = true;', '    PublicPromptScope public_scope("question", question_, choices, def);'),
    ('    return tty_get_ext_cmd();', '    PublicPromptScope public_scope("extended_command", nullptr, nullptr, 0);'),
    ('    in_getlin = true;', '    PublicPromptScope public_scope("text", prompt, nullptr, 0);'),
    ('    int response = tty_select_menu(wid, how, menu_list);', '    PublicPromptScope public_scope("menu", nullptr, nullptr, 0);\n    PublicMenuScope public_menu_scope(wid);'),
]:
    assert text.count(needle) == 1
    text = text.replace(needle, addition + '\n' + needle)
path.write_text(text)
tty = BASE / '_work/source/win/tty/wintty.c'
tty_text = tty.read_text()
assert 'nle_public_menu_page' not in tty_text
# Both input paths in process_menu_window expose only the page being displayed.
for needle in ('            dmore(cw, resp);', '            xwaitforspace(resp);'):
    assert tty_text.count(needle) == 1
    tty_text = tty_text.replace(needle,
        '            nle_public_menu_page(window, curr_page);\n' + needle)
tty_text = 'extern void nle_public_menu_page(int, int);\n' + tty_text
tty.write_text(tty_text)
print('Applied public shadow hooks; response execution remains opt-in')

cmd = BASE / '_work/source/src/cmd.c'
cmd_text = cmd.read_text()
assert 'nle_public_command_begin' not in cmd_text
needle = '    iflags.in_parse = TRUE;'
assert cmd_text.count(needle) == 1
cmd_text = cmd_text.replace(needle, needle + '\n    nle_public_command_begin();')
cmd.write_text('extern void nle_public_command_begin(void);\n' + cmd_text)
