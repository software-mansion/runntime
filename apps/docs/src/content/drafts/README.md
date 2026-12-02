# Drafts

Content that is written but not published yet. Nothing in this directory is
routed — it sits outside `src/content/docs/`, which is the base directory
Starlight's content collection loads from.

`core/` holds the `runntime/core` reference. It is deliberately unpublished
while core is a beta preview. To publish it: move its pages to
`src/content/docs/core/` and list them under the `Core` topic in
`starlightSidebarTopics(...)` in `astro.config.mjs`.
