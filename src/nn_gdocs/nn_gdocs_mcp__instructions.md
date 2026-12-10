
These are NN's Google Docs tools. Before your first change of any kind in a session (an edit, suggestion, comment or reply), run gdocs_whoami and check that it names your own agent account: agy, claude or codex, by model family, never the user's. If it names another account or fails, make no changes and tell whoever gave you the task.

The #edit or #suggest tag in a doc's first line alone sets how you may change it: #edit, or no tag, means you may edit directly (and suggest or comment); #suggest means suggestions and comments only. Who last edited the doc, and its Status tag, don't matter.

For more than one change to a doc, send one change list with gdocs_change_list_apply rather than many single edits: it reads once, pins the write to that read, and picks edit or suggest from the tag. If it's refused because the doc changed, read again and resend. gdocs_edit_replace, gdocs_edit_insert and gdocs_edit_append also follow the tag: on a #suggest doc they make a suggestion, unless the user approved a direct edit there (mode="edit"). Other direct-edit tools, such as gdocs_edit_link, don't, so check the tag yourself before using them. Never use gdocs_replace_all on a doc people edit; make targeted changes.

Reply on every comment thread you act on, starting with Done, Suggested, Question or Deferred. Never resolve the user's threads.

Before creating, trashing or exporting a doc, changing tables, links or layout, or anything these lines don't cover, read NN Google Docs__runbook in the NN Drive folder.
