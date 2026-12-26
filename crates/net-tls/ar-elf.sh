#!/bin/sh
# The archiver for the bare target (see `.cargo/config.toml`). Apple's `ar`
# drops every ELF object when it writes a symbol table, so none is written:
# `rustc` reads the members itself. GNU `ar` accepts the same arguments.
op=$1
shift
case "$op" in
    s) exit 0 ;;
    cq*) exec ar "${op}S" "$@" ;;
    *) exec ar "$op" "$@" ;;
esac
