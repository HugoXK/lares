def resolve(path, strategy):
    text = open(path, encoding="utf-8").read()
    lines = text.split("\n")
    out = []
    i = 0
    n = 0
    while i < len(lines):
        if lines[i].startswith("<<<<<<<"):
            n += 1
            j = i + 1
            ours, theirs = [], []
            while not lines[j].startswith("======="):
                ours.append(lines[j]); j += 1
            j += 1
            while not lines[j].startswith(">>>>>>>"):
                theirs.append(lines[j]); j += 1
            choice = strategy(path, n, ours, theirs)
            out.extend(choice)
            i = j + 1
        else:
            out.append(lines[i]); i += 1
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(out))
    return n

def take_theirs(path, n, ours, theirs):
    return theirs

UNION = """    if getattr(args, "action", None) == "shred":
        return _keys_shred(args)

    if not getattr(args, "action", None):
        print(
            "usage: lares keys {create,list,rotate,revoke,check,shred}",
            file=sys.stderr,
        )""".split("\n")

def cli_union(path, n, ours, theirs):
    if n == 2:
        return UNION
    return theirs

for p in ["CHANGELOG.md", "docs/OPERATIONS.md", "docs/reference/CLI.md", "tests/test_keys_cli.py"]:
    print(p, "resolved", resolve(p, take_theirs))
print("lares/cli.py resolved", resolve("lares/cli.py", cli_union))
