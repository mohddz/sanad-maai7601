"""The allowlisted interface shared by the benchmark exporter and rankers."""

from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PublicModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Passage(PublicModel):
    passage_id: str
    text: str = Field(min_length=1)


class Case(PublicModel):
    case_id: str
    passages: list[Passage] = Field(min_length=1)


class Query(PublicModel):
    query_id: str
    case_id: str
    text: str = Field(min_length=1)


class PublicBundle(PublicModel):
    cases: list[Case] = Field(min_length=1)
    queries: list[Query] = Field(min_length=1)

    @model_validator(mode="after")
    def check_keys(self) -> "PublicBundle":
        cases = {case.case_id for case in self.cases}
        if len(cases) != len(self.cases):
            raise ValueError("Duplicate case IDs")
        if len({query.query_id for query in self.queries}) != len(self.queries):
            raise ValueError("Duplicate query IDs")
        if {query.case_id for query in self.queries} != cases:
            raise ValueError("Every case must have queries and every query must refer to a case")
        for case in self.cases:
            if len({p.passage_id for p in case.passages}) != len(case.passages):
                raise ValueError(f"Duplicate passage IDs in {case.case_id}")
        return self

    def digest(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()
