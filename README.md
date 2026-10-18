# plate

Vector symbolic interpreter for a subset of LISP.

# Interacting

To see the full commands of the interpreter, run
```sh
$ uv run plate --help
```

This should give the usage:
```sh
$ uv run plate --help
usage: plate [-h] [-s {list,residue}] [-l {rfp,kanerva}] [-v {unitary,gaussian}] [-i TEXT] [-r] [-k] [file]

positional arguments:
  file                  Path to a LISP file to be interpreted

options:
  -h, --help            show this help message and exit
  -s, --integer-scheme {list,residue}
                        Integer encoding scheme (default: list)
  -l, --list-scheme {rfp,kanerva}
                        List encoding scheme (default: kanerva)
  -v, --vector-scheme {unitary,gaussian}
                        Vector generation scheme (default: unitary)
  -i, --interpret TEXT  interpret TEXT directly instead of reading a file
  -r, --repl            Start an interactive REPL
  -k, --save-temps      Keep intermediate files instead of deleting them (default: True)
```

To run the repl, run
```sh
$ uv run plate -r
```

For the optional commands in the repl, type
```sh
plate> ]help
  ]help                       Show this list of commands
  ]quit                       Exit the REPL (Ctrl+D also works)
  ]debug                      Dump the current REPL state
  ]int [list|residue]         Set the integer encoding scheme, or show it if no argument is given
  ]list [rfp|kanerva]         Set the list encoding scheme, or show it if no argument is given
  ]vector [unitary|gaussian]  Set how vector-symbols are drawn, or show it if no argument is given
  ]dim [N]                    Set the dimension of vector-symbols, or show it if no argument is given
  ]graph EXPR                 Draw how EXPR is encoded, and what its variables are bound to
  ]graph-value EXPR           Evaluate EXPR, keeping its definitions, and draw how its value is encoded
  ]env                        Draw the definitions made so far, and how full the memories are
```

# Hacking

This project uses [`uv`](https://docs.astral.sh/uv/). Download it,
and run:
```bash
$ uv sync
```

In order to contribute to the code, we use [basedpyright](https://github.com/DetachHead/basedpyright)
for typechecking
and [ruff](https://docs.astral.sh/uv/guides/tools/) for formatting.

After making changes, run:
```sh
$ uv run ruff format
$ uv run basedpyright
```
This should format the changes made according to the style conventions,
as well as indicate any potential type errors.

Functions are documented with the following format:
```py
def foo(arg1: Type1, ...) -> Bar:
    """One line description of function.

    Any extra notes

    Args:
        arg1: Description, shape...
    
    Returns:
        Description of what is returned

    Raises:
        Any exceptions raised and when
```