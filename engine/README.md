# Source layout and equivalence

`install.py` applies checked edits to pristine SGLang at
`18d1810b87b183902d357d70e200fa4756aca8c8`. Large source literals from
the measured installer are readable files under `sources/`. Their paths name their installed destination and distinguish intermediate
variants and patch hunks. The manifest records both distribution and installed SHA-256 digests. `source-map.json` maps variant
files to their installed paths; `source-hashes.json` covers extracted literals.
Some files are intermediate versions used to construct the final tree.

The release installer and measured installer produced byte-identical complete
source trees: 15,183 files, with the Python source tree digest
`8174843f46fe16030b5e1c3838937c03e3c55db7b8c818368092f7b8accad3f9`.
This proves source equivalence, not binary equivalence across CUDA toolchains.
The build verifies this digest again. No CUDA binaries are included here.

The original runtime includes a process-local Unix control socket in a private
home directory (`.sgl-control/reload.sock`) for the forward-reload plugin.
Treat access to the container user as access to server code execution.
The TCP API binds to loopback and has no authentication.

The launcher uses three NEXTN steps for 1, 2 and 4 users, two for 8, 16
and 32, and one for 64. These select configurations, not concurrency caps:
all use a maximum of 128 running requests. It uses grouped verification,
SM103a GDP kernels, specialized small-row MoE kernels and attention paths,
and a dual graph with a draft vocabulary shortlist (static 49,152 plus
an 8,192 prefix setting). The target still verifies proposals with full logits.
Draft shortlisting favors English and code and can change proposal acceptance.
The tokenizer's 2,048 MB cache is process-local; it does not persist across
server restarts. Prefix caching, graph warmup and repeated prompts affect speed.

Distributed source files carry a prominent modification notice. The installer
verifies each distribution hash, removes exactly the separately recorded leading
notice, then verifies the installed hash. It preserves all original upstream
notices. This keeps generated source and kernel bytes identical to the measured
build. Adding the distribution comments leaves parseable Python ASTs unchanged;
non-Python source is verified by exact post-removal byte comparison.

`compiled-equivalence.json` records a second check: new compilations of the six
measured PTX kernel sources and their release-installed counterparts, using
CUDA 13.4.59 and the runtime flags, produced identical `.nv_fatbin` hashes.
This comparison used one pinned toolchain; it does not compare historical
binaries or establish equivalence across different toolchains.
