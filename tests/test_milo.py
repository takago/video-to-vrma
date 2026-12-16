import importlib.util
import json
import struct
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('fetch_milo',Path(__file__).resolve().parents[1]/'tools'/'fetch-milo.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def glb(doc):
    raw=json.dumps(doc).encode()
    raw+=b' '*(-len(raw)%4)
    return struct.pack('<4sIII4s',b'glTF',2,20+len(raw),len(raw),b'JSON')+raw

def test_local_copy_and_existing(tmp_path,monkeypatch):
    src=tmp_path/'original.vrm'
    src.write_bytes(glb({'asset':{'version':'2.0'},'extensions':{'VRMC_vrm':{}}}))
    dest=tmp_path/'app'/'milo.vrm'
    monkeypatch.setattr(module,'urlopen',lambda *a,**k: pytest.fail('unexpected network'))
    module.install(dest,src)
    assert dest.read_bytes()==src.read_bytes()
    module.install(dest)
    assert dest.read_bytes()==src.read_bytes()

@pytest.mark.parametrize('data',[b'not a vrm',glb({'extensions':{}}),glb({'extensions':{'VRMC_vrm':{}},'images':[{'uri':'https://example.org/a.png'}]})])
def test_reject_invalid(data):
    with pytest.raises(ValueError): module.validate(data)
