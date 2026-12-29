# Bad deploy
Signs: new errors or exceptions such as KeyError start right after a new version.
Fix: roll back to the previous version, then debug.
Check: do the errors come from code that changed in the deploy?
