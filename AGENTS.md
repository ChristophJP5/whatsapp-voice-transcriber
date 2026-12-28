## SpannerCG code graph

This repository is indexed locally with SpannerCG (Spanner Omni). Prefer it over `grep`/`find`/full-file reads when exploring code, tracing call paths, or checking change impact.

- **MCP tool:** `spannercg_explore` — one call returns the relevant verbatim source, call paths, and blast radius. `spannercg_list_repos` lists the other indexed repositories.
- **CLI fallback:** `spannercg explore "<symbols or question>"`, `spannercg callers <symbol>`, `spannercg impact <symbol>`, `spannercg affected <file>`.
- The graph reflects the last indexed state, not uncommitted edits. After changing code, run `spannercg sync` to keep it fresh.

If SpannerCG is not set up (no `spannercg` CLI or MCP tool, no `.spannercg/`, or the backend is unreachable), set it up locally before falling back to plain file search:

1. Start the backend: `docker start spannercg-omni`. If the container does not exist, create it: `docker run -d --name spannercg-omni --network host --cpus=2 --restart unless-stopped -v spannercg-omni:/spanner us-docker.pkg.dev/spanner-omni/images/spanner-omni:2026.r4-lts.3 start-single-server` (Docker Desktop on macOS requires enabled host networking).
2. Install/configure the CLI: `npm install -g @google-cloud/spannercg` if `spannercg` is missing; `spannercg setup --backend omni` writes `~/.config/spannercg/config.json`.
3. Attach or index this repo: check `spannercg repos` for the `repoId` from `spannercg.json`. If it is already published, run `spannercg sync`; otherwise run `spannercg census --yes .` then `spannercg index --store-source`. Keep `.spannercg/` local and commit `spannercg.json`.
4. Wire the agent if its MCP server is missing: `spannercg install --target opencode --location global --yes` for opencode, or add the stdio server `spannercg serve --mcp` to `~/.omp/agent/mcp.json` under `mcpServers` for omp.
