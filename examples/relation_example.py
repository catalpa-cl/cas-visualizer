import tempfile
import webbrowser
from pathlib import Path

from cassis import Cas, load_dkpro_core_typesystem
from cassis.typesystem import TYPE_NAME_ANNOTATION, TYPE_NAME_STRING

from cas_visualizer import RelationVisualizer

ENTITY = "custom.Entity"
RELATION = "custom.Relation"
LINK = "de.tudarmstadt.ukp.dkpro.core.api.coref.type.CoreferenceLink"
CHAIN = "de.tudarmstadt.ukp.dkpro.core.api.coref.type.CoreferenceChain"

ts = load_dkpro_core_typesystem()
Entity = ts.create_type(ENTITY)
ts.create_feature(Entity, "label", TYPE_NAME_STRING)
Relation = ts.create_type(RELATION, supertypeName=TYPE_NAME_ANNOTATION)
ts.create_feature(Relation, "source", Entity)
ts.create_feature(Relation, "target", Entity)
ts.create_feature(Relation, "relationType", TYPE_NAME_STRING)

cas = Cas(ts)
cas.sofa_string = (
    "Alice works at Acme Corp. in Hagen. She founded the company with Bob, "
    "who is her brother. He still lives in Berlin."
)


def annotate(type_name, text, **features):
    begin = cas.sofa_string.index(text)
    fs = ts.get_type(type_name)(begin=begin, end=begin + len(text), **features)
    cas.add(fs)
    return fs


alice = annotate(ENTITY, "Alice", label="PER")
acme = annotate(ENTITY, "Acme Corp.", label="ORG")
hagen = annotate(ENTITY, "Hagen", label="LOC")
bob = annotate(ENTITY, "Bob", label="PER")
berlin = annotate(ENTITY, "Berlin", label="LOC")

for source, target, relation_type in [
    (alice, acme, "EMPLOYED_BY"),
    (acme, hagen, "LOCATED_IN"),
    (bob, acme, "FOUNDER_OF"),
    (bob, berlin, "LIVES_IN"),
]:
    cas.add(
        Relation(
            begin=target.begin,
            end=target.end,
            source=source,
            target=target,
            relationType=relation_type,
        )
    )

# Coreference chains are linked lists
for mentions in (["Alice", "She", "her"], ["Acme Corp.", "the company"], ["Bob", "who", "He"]):
    links = [annotate(LINK, mention) for mention in mentions]
    for link, following in zip(links, links[1:]):
        link.next = following
    cas.add(ts.get_type(CHAIN)(first=links[0]))

out = Path(tempfile.mkdtemp())

# Relations with a source and a target
vis = RelationVisualizer()
vis.add_type(ENTITY, feature="label")
vis.add_relation(RELATION, feature="relationType")
view = vis.build(cas)
view.save(out / "relations.png", width=600)  # needs the png extra
webbrowser.open(view.save(out / "relations.html").as_uri())

# Coreference
vis = RelationVisualizer()
vis.add_chain(CHAIN)
webbrowser.open(vis.build(cas).save(out / "coreference.html").as_uri())
