"""Freeze an AMASS development partition and explicitly verify the reviewed exclusion."""
import argparse
import json
from pathlib import Path
from walk_like_that.data.amass_protocol import build_protocol,validate_protocol
from walk_like_that.data.preprocess_amass import file_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True);p.add_argument('--source-root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();path=Path(a.cache)/'manifest.json';m=json.loads(path.read_text())
    protocol=build_protocol(m,file_hash(path),Path(a.source_root));sha=validate_protocol(protocol,m,file_hash(path))
    with Path(a.output).open('x') as f:json.dump(protocol,f,indent=2);f.write('\n')
    print(json.dumps(dict(partition_sha256=sha,counts={k:len(v) for k,v in protocol['splits'].items()},
        probes={k:len(v) for k,v in protocol['development_probes'].items()})))

if __name__=='__main__':main()
