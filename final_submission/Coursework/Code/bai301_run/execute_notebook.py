# OpenAI Codex headless notebook execution with an explicit Python interpreter.
import argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient

parser=argparse.ArgumentParser()
parser.add_argument("notebook",type=Path)
parser.add_argument("executed",type=Path)
args=parser.parse_args()
nb=nbformat.read(args.notebook,as_version=4)
client=NotebookClient(nb,kernel_name="python3",timeout=None,resources={"metadata":{"path":str(args.notebook.resolve().parent)}})
try:
    client.execute()
finally:
    args.executed.parent.mkdir(parents=True,exist_ok=True)
    nbformat.write(nb,args.executed)

