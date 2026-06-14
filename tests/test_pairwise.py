import pandas as pd

from automated_re_rpl.pairwise import (
    build_pairwise_datasets,
    build_requirement_pair_candidates,
    class_diagram_plantuml,
)


def test_build_pairwise_datasets():
    requirements = pd.DataFrame(
        [
            {
                "Problem": "A customer places an order. The order has a status.",
                "Class": "Customer, Order",
                "Atributes": "Customer [Name], Order [Status]",
                "Relationship": "Customer and Order",
            }
        ]
    )
    class_attribute, class_class, audit = build_pairwise_datasets(requirements)
    assert len(class_attribute) == 4
    assert class_attribute["Label"].sum() == 2
    assert len(class_class) == 1
    assert class_class.iloc[0]["Label"] == 1
    assert audit.iloc[0]["Uncovered_Class_Relationships"] == 0


def test_build_requirement_candidates_and_plantuml():
    problem = "A customer places an order. The order has a status."
    class_attribute, class_class = build_requirement_pair_candidates(
        problem,
        ["Customer", "Order"],
        ["Name", "Status"],
    )
    assert len(class_attribute) == 4
    assert len(class_class) == 1

    class_attribute["Prediction"] = [1, 0, 0, 1]
    class_class["Prediction"] = [1]
    source = class_diagram_plantuml(
        ["Customer", "Order"], class_attribute, class_class
    )
    assert 'class "customer" as customer' in source
    assert "+ name" in source
    assert "customer -- order" in source
