"""Offline checks for the published ZIP, version pins and mode selection."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs/user'
KIT = ROOT / 'tools/mac/LCProp-Mac'
SPEC = importlib.util.spec_from_file_location("mac_installer", KIT / "installer.py")
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)
PROFILE = json.loads((KIT / 'profile.json').read_text())


class MacKitTests(unittest.TestCase):
    def test_download_matches_sources_and_guide(self):
        files = {name: KIT / name for name in
                 ('README.txt', 'Install.command', 'installer.py', 'profile.json')}
        files['requirements.txt'] = DOCS / 'desktop-macos-arm64-requirements.txt'
        installer.validate_profile(PROFILE, files['requirements.txt'])
        with ZipFile(DOCS / 'LCProp-Mac.zip') as archive:
            names = list(files)
            for patch in PROFILE['overlays']:
                names.append(patch['file'])
                data = archive.read('LCProp-Mac/' + patch['file'])
                self.assertEqual(hashlib.sha256(data).hexdigest(), patch['sha256'])
            self.assertCountEqual(archive.namelist(), ['LCProp-Mac/' + name for name in names])
            for name, source in files.items():
                self.assertEqual(archive.read('LCProp-Mac/' + name), source.read_bytes(), name)
            self.assertTrue(archive.getinfo('LCProp-Mac/Install.command').external_attr >> 16 & 0o100)
        guide = (DOCS / 'quick_start.md').read_text()
        for repo, source in PROFILE['sources'].items():
            self.assertIn(f"git -C {repo} checkout --detach {source['commit']}", guide)

    def test_side_by_side_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp).resolve() / 'old'
            old.mkdir()
            dest = old.parent / 'new'
            receipt = old / 'receipt.json'
            self.assertIsNone(installer.validate_previous('install', '', PROFILE, dest))
            for identical in (True, False):
                previous = json.loads(json.dumps(PROFILE))
                if not identical:
                    previous['sources']['LaunchPlane']['commit'] = 'b71d125eb08074b0992dc849a5f4fc39e45eabc2'
                    previous['sources']['LaunchPlane']['sha256'] = '080caa4d8d5237f3283b777aad6f34809ecb50265f93aae6a4119b2821f483de'
                original = json.dumps(dict(profile=previous, status='verified'))
                receipt.write_text(original)
                ok, rejected = ('reinstall', 'update') if identical else ('update', 'reinstall')
                self.assertEqual(installer.validate_previous(ok, old, PROFILE, dest), str(old))
                with self.assertRaises(ValueError):
                    installer.validate_previous(rejected, old, PROFILE, dest)
                with self.assertRaises(ValueError):
                    installer.validate_previous(ok, old, PROFILE, old / 'nested')
                self.assertEqual(original, receipt.read_text())
                self.assertFalse(dest.exists())


if __name__ == '__main__':
    unittest.main()
