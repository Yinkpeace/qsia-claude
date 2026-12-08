from agents.hgcfbc import HGCFBCAgent
from agents.hiql import HIQLAgent
from agents.sharsa import SHARSAAgent
from agents.gclaom import GCLAOMAgent
from agents.hiql_gclaom import HIQL_GCLAOMAgent
from agents.qsia import QSIAAgent
from agents.qsia_c import QSIACAgent
from agents.qsia_e import QSIAEAgent
from agents.hiql_e import HIQLEAgent
from agents.gcbc import GCBCAgent
from agents.gcivl_h import GCIVLHAgent

agents = dict(
    hgcfbc=HGCFBCAgent,
    hiql=HIQLAgent,
    sharsa=SHARSAAgent,
    gclaom=GCLAOMAgent,
    hiql_gclaom=HIQL_GCLAOMAgent,
    qsia=QSIAAgent,
    qsia_c=QSIACAgent,
    qsia_e=QSIAEAgent,
    hiql_e=HIQLEAgent,
    gcbc=GCBCAgent,
    gcivl_h=GCIVLHAgent,
)
