"""SQLite-backed store for prompts, runs, and per-example results.

Schema:
- prompts(id, name, source, created_at)
- runs(id, prompt_id, evalset, provider, model, created_at, status, notes)
- results(id, run_id, idx, input_json, output, target, score, latency_ms,
          tokens_in, tokens_out, error)
"""

import datetime as _dt
from typing import List, Optional

from sqlmodel import Field, SQLModel, Session, create_engine, select


class Prompt(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    source: str
    created_at: _dt.datetime = Field(default_factory=_dt.datetime.utcnow)


class Run(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    prompt_id: int = Field(foreign_key="prompt.id")
    evalset: str
    provider: str
    model: str
    status: str = "pending"
    notes: Optional[str] = None
    created_at: _dt.datetime = Field(default_factory=_dt.datetime.utcnow)


class Result(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="run.id")
    idx: int
    input_json: str
    output: Optional[str] = None
    target: Optional[str] = None
    score: Optional[float] = None
    latency_ms: Optional[int] = None
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    error: Optional[str] = None


class Store(object):
    def __init__(self, db_path="runs.db"):
        self.db_path = db_path
        self.engine = create_engine(
            "sqlite:///%s" % db_path,
            connect_args={"check_same_thread": False},
        )
        SQLModel.metadata.create_all(self.engine)

    def session(self):
        return Session(self.engine)

    # convenience helpers --------------------------------------------------

    def upsert_prompt(self, name, source):
        with self.session() as s:
            existing = s.exec(select(Prompt).where(Prompt.name == name)).first()
            if existing:
                if existing.source != source:
                    existing.source = source
                    s.add(existing)
                    s.commit()
                    s.refresh(existing)
                return existing
            p = Prompt(name=name, source=source)
            s.add(p)
            s.commit()
            s.refresh(p)
            return p

    def create_run(self, prompt_id, evalset, provider, model, notes=None):
        with self.session() as s:
            r = Run(
                prompt_id=prompt_id,
                evalset=evalset,
                provider=provider,
                model=model,
                notes=notes,
            )
            s.add(r)
            s.commit()
            s.refresh(r)
            return r

    def add_result(self, run_id, idx, input_json, output=None, target=None,
                   score=None, latency_ms=None, tokens_in=None,
                   tokens_out=None, error=None):
        with self.session() as s:
            row = Result(
                run_id=run_id, idx=idx, input_json=input_json,
                output=output, target=target, score=score,
                latency_ms=latency_ms, tokens_in=tokens_in,
                tokens_out=tokens_out, error=error,
            )
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def finish_run(self, run_id, status="done"):
        with self.session() as s:
            r = s.get(Run, run_id)
            r.status = status
            s.add(r)
            s.commit()

    def update_score(self, run_id, idx, score):
        """Persist a computed score on a stored Result row."""
        with self.session() as s:
            row = s.exec(
                select(Result).where(
                    (Result.run_id == run_id) & (Result.idx == idx)
                )
            ).first()
            if row is None:
                return None
            row.score = float(score) if score is not None else None
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def list_runs(self):
        with self.session() as s:
            return list(s.exec(select(Run).order_by(Run.created_at.desc())))

    def results_for(self, run_id):
        with self.session() as s:
            return list(s.exec(select(Result).where(Result.run_id == run_id)))
