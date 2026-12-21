# Maintaining the Mac installer

The [desktop quick start](../../docs/user/quick_start.md) links the distributable
ZIP. Use the ZIP for installations. The folder here contains only the source
files for assembling it.

Run from the repository root with Python 3.12.

```sh
python3.12 tools/mac/build.py
python3.12 tools/mac/test_kit.py
```

The builder packages the desktop requirements and the accepted Mac startup
color-scale correction. It checks the original and corrected file hashes,
and uses the pinned LCProp commit if the working copy of the GUI has changed.
Keep that commit available locally when building. Once the source revision
includes the fix, retire the extra correction and update the checks together.

To refresh the kit, pin reviewed commits and archive checksums in
[profile.json](LCProp-Mac/profile.json), update the guide and bundled README,
then rebuild. Check the ZIP contents and the command file's executable bit.
The offline tests check the package against the tracked inputs and exercise
mode selection. They do not install Python or launch a GUI.

Before distributing, extract the ZIP on Apple silicon. Use an empty temporary
root with `--root` and a separate home for the test. Install an older kit as
the update baseline. Test the new kit with a fresh install, a reinstall from
that fresh receipt, and an update from the old receipt. Verify each new
receipt and both launchers. Check Beam at the default window sizes and after
resizing. Compare the prior receipts, launchers and installed sources before
and after. No calculations are needed.
