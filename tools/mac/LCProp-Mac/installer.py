"""Install only into a new bootstrap-created prefix; never migrate user data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_profile(profile, requirements):
    if profile.get('python') != '3.12.13':
        raise ValueError('This bootstrap requires Python 3.12.13')
    if set(profile.get('sources', {})) != {'LCProp', 'LaunchPlane'}:
        raise ValueError('Profile must identify both compatible sources')
    for entry in profile['sources'].values():
        if not re.fullmatch('[0-9a-f]{40}', entry['commit']) or not re.fullmatch('[0-9a-f]{64}', entry['sha256']):
            raise ValueError('Sources must have full commit and archive checksum identities')
    if digest(requirements) != profile['requirements_sha256']:
        raise ValueError('Requirements checksum mismatch')


def validate_previous(mode, previous, profile, destination):
    if mode == 'install':
        return None
    if not previous:
        raise ValueError('Previous installation is required')
    old = Path(previous).resolve()
    if old == destination or old in destination.parents:
        raise ValueError('New installation cannot be inside the previous installation')
    receipt = json.loads((old / 'receipt.json').read_text())
    if receipt.get('status') != 'verified':
        raise ValueError('Previous installation was not verified')
    identical = (receipt['profile']['sources'] == profile['sources']
                 and receipt['profile'].get('overlays', []) == profile.get('overlays', [])
                 and receipt['profile'].get('requirements_sha256') == profile.get('requirements_sha256')
                 and receipt['profile'].get('python') == profile.get('python'))
    if mode == 'reinstall' and not identical:
        raise ValueError('Reinstall requires the same source pair and patches; use update for new sources')
    if mode == 'update' and identical:
        raise ValueError('Selected source pair and patches are already installed; use reinstall for a clean copy')
    return str(old)



def safe_child(root, relative):
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe overlay path')
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError('Overlay escapes its root')
    return path


def apply_overlays(profile, bundle, sources):
    pending = []
    for overlay in profile.get('overlays', []):
        if overlay['source'] not in sources:
            raise ValueError('Unknown overlay source')
        replacement = safe_child(bundle, overlay['file'])
        target = safe_child(sources[overlay['source']], overlay['path'])
        if digest(replacement) != overlay['sha256']:
            raise ValueError('Overlay checksum mismatch')
        if digest(target) != overlay['before_sha256']:
            raise ValueError('Overlay base checksum mismatch')
        pending.append((replacement, target))
    # Validate every replacement before changing the fresh source tree.
    for replacement, target in pending:
        shutil.copyfile(replacement, target)


def run(args, **kwargs):
    subprocess.run([str(a) for a in args], check=True, **kwargs)


def unpack(archive, target):
    # Disallow links entirely; these source releases do not need them.
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError('Unexpected special archive member')
            if Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                raise ValueError('Unsafe archive path')
        tar.extractall(target, members=members, filter='data')
    roots = list(target.iterdir())
    if len(roots) != 1 or not (roots[0] / 'pyproject.toml').is_file():
        raise ValueError('Unexpected source layout')
    return roots[0]


VERIFY = '''
import importlib, importlib.metadata as md, json, pathlib, platform, sys
assert sys.version_info[:3] == (3,12,13)
assert platform.machine() == 'arm64'
from launchplane.serialization import SCHEMA_VERSION, beam_stack_to_dict, beam_stack_from_dict
from launchplane.model import BeamStackDefinition, BeamDefinition
assert SCHEMA_VERSION == 4
stack = BeamStackDefinition(beams=(BeamDefinition(name='installation-check'),))
assert beam_stack_from_dict(beam_stack_to_dict(stack)) == stack
from launchplane.launchpane import LaunchPlaneWidget
for method in ('set_resolved_preview', 'set_inverse_resolver', 'set_beam_stack'):
    assert callable(getattr(LaunchPlaneWidget, method))
# Imports only: no QApplication, main window, worker, propagation or preview is constructed.
modules = ('lcprop.lc.gui.app','lcprop.pr.gui.app','lcprop.adapters.launchplane')
origins = {}
for name in modules:
    module = importlib.import_module(name)
    origin = pathlib.Path(module.__file__).resolve()
    assert pathlib.Path(sys.prefix).resolve() in origin.parents, str(origin)
    origins[name] = str(origin)
from PySide6.QtCore import QLibraryInfo
plugins = pathlib.Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
assert (plugins/'platforms'/'libqcocoa.dylib').is_file()
print(json.dumps({'python':sys.version,'prefix':sys.prefix,'schema':SCHEMA_VERSION,'origins':origins,'versions':{n:md.version(n) for n in ('lcprop','launchplane','PySide6','numpy','scipy')},'calculations_started':False}, indent=2))
'''


def install(destination, profile_file, requirements, mode='install', previous='', executor=run, verifier=None):
    destination = Path(destination).resolve()
    profile = json.loads(Path(profile_file).read_text())
    validate_profile(profile, requirements)
    previous = validate_previous(mode, previous, profile, destination)
    if not (destination / 'INCOMPLETE').is_file() or (destination / 'receipt.json').exists():
        raise ValueError('Destination must be a new incomplete bootstrap installation')
    for name in ('sources', 'downloads', 'user-data', 'config', 'mpl-cache'):
        (destination / name).mkdir()  # Fail instead of reusing existing contents.
    shutil.copyfile(requirements, destination / 'requirements.txt')
    (destination / 'profile.json').write_text(json.dumps(profile, indent=2)+'\n')
    sources = {}
    for name, entry in profile['sources'].items():
        archive = destination / 'downloads' / (name + '.tar.gz')
        url = f"https://codeload.github.com/mcroning/{name}/tar.gz/{entry['commit']}"
        executor(['/usr/bin/curl','--fail','--location','--silent','--show-error','--connect-timeout','20','--max-time','180','--retry','2',url,'-o',archive])
        if digest(archive) != entry['sha256']:
            raise ValueError(f'{name} archive checksum mismatch')
        target = destination / 'sources' / name
        target.mkdir()
        sources[name] = unpack(archive, target)
    apply_overlays(profile, Path(profile_file).resolve().parent, sources)
    py = destination / '.venv/bin/python'
    pip = [py, '-I', '-m', 'pip', '--isolated']
    executor(pip+['install','--index-url','https://pypi.org/simple','--require-hashes','--only-binary=:all:','-r',destination/'requirements.txt'])
    executor(pip+['install','--index-url','https://pypi.org/simple','--no-deps',sources['LaunchPlane'],str(sources['LCProp'])+'[gui]'])
    executor(pip+['check'])
    for overlay in profile.get('overlays', []):
        installed = safe_child(destination / '.venv/lib/python3.12/site-packages', overlay['installed_path'])
        if digest(installed) != overlay['sha256']:
            raise ValueError('Installed overlay checksum mismatch')
    env = dict(os.environ, MPLCONFIGDIR=str(destination/'mpl-cache'), XDG_CONFIG_HOME=str(destination/'config'), LC_ALL='en_US.UTF-8')
    if verifier is None:
        with open(destination/'verification.json','w') as out:
            executor([py,'-I','-c',VERIFY], env=env, stdout=out)
    else:
        verifier(destination)
    verification = json.loads((destination/'verification.json').read_text())
    with open(destination/'installed-packages.txt','w') as out:
        executor(pip+['freeze'], stdout=out)
    # Publish launchers only after every verification has succeeded.
    for route in ('LC', 'PR'):
        text = '''#!/bin/bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/user-data"
exec /usr/bin/env -i HOME="$HOME" USER="${USER:-user}" PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR="${TMPDIR:-/tmp}" PYTHONNOUSERSITE=1 XDG_CONFIG_HOME="$HERE/config" MPLCONFIGDIR="$HERE/mpl-cache" "$HERE/.venv/bin/python" -I -m lcprop.ROUTE.gui.app
'''.replace('ROUTE', route.lower())
        path = destination / f'Open {route}.command'
        path.write_text(text)
        path.chmod(0o755)
    receipt = {'status':'verified','mode':mode,'previous':previous,'profile':profile,'verification':verification,'no_calculations':True}
    (destination/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (destination/'INCOMPLETE').unlink()
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination',required=True)
    parser.add_argument('--profile',required=True)
    parser.add_argument('--requirements',required=True)
    parser.add_argument('--mode',choices=['install','reinstall','update'],default='install')
    parser.add_argument('--previous',default='')
    args = parser.parse_args()
    install(args.destination,args.profile,args.requirements,args.mode,args.previous)
