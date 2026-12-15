-- Day 4 - Task 4: guardrails in the DATABASE.
--
-- Rule: the agent may only RECOMMEND (credit_memos.recommendation).
--       The FINAL decision is written only by a human, through decide.py.
--
-- Why in the database and not only in the prompt?
--   A prompt can be ignored or tricked (prompt injection). A database trigger
--   cannot: even if the agent's code tried to write the decision, Postgres refuses.
--
-- How the database knows it is a human:
--   decide.py turns on the setting app.human_decision = 'on' for ONE transaction.
--   Nothing else does (the MCP server has no "decide" tool), so every other
--   write to the decision fields is refused.
--
-- Safe to run more than once. Apply with:
--   uv run python -m ai_learning_10dec.decide --apply-schema
--   (or paste this file into the Supabase SQL editor)


-- ─────────────────────────────────────────────────────────────────────────────
-- 1. New columns: the human's decision, who made it, and when
-- ─────────────────────────────────────────────────────────────────────────────
alter table credit_memos
    add column if not exists final_decision text,
    add column if not exists decided_by     text,
    add column if not exists decided_at     timestamptz;

-- Only two final outcomes. ("review" is a recommendation, not a decision.)
alter table credit_memos drop constraint if exists credit_memos_final_decision_check;
alter table credit_memos add constraint credit_memos_final_decision_check
    check (final_decision in ('approved', 'rejected'));

-- All three are filled together, or none of them
alter table credit_memos drop constraint if exists credit_memos_decision_complete;
alter table credit_memos add constraint credit_memos_decision_complete
    check (
        (final_decision is null) = (decided_by is null)
        and (final_decision is null) = (decided_at is null)
    );


-- ─────────────────────────────────────────────────────────────────────────────
-- 2. Helper: is this transaction the human decision path?
-- ─────────────────────────────────────────────────────────────────────────────
create or replace function is_human_decision() returns boolean
language sql stable as $$
    select coalesce(current_setting('app.human_decision', true), '') = 'on'
$$;


-- ─────────────────────────────────────────────────────────────────────────────
-- 3. Lock the decision fields on credit_memos
-- ─────────────────────────────────────────────────────────────────────────────
create or replace function protect_memo_decision() returns trigger
language plpgsql as $$
begin
    -- A new memo (the agent's draft) can never arrive already decided
    if tg_op = 'INSERT' then
        if new.final_decision is not null or new.decided_by is not null
           or new.decided_at is not null then
            raise exception 'GUARDRAIL: a new memo cannot contain a final decision. Only a human can decide (decide.py).';
        end if;
        return new;
    end if;

    -- UPDATE: did anyone touch the decision fields?
    if (new.final_decision, new.decided_by, new.decided_at)
       is distinct from (old.final_decision, old.decided_by, old.decided_at) then

        if not is_human_decision() then
            raise exception 'GUARDRAIL: final_decision can only be set by a human underwriter (decide.py).';
        end if;

        if old.final_decision is not null then
            raise exception 'GUARDRAIL: memo % was already decided (%); decisions are final.', old.id, old.final_decision;
        end if;
    end if;

    -- After a decision, the AI's draft is frozen too (audit trail)
    if old.final_decision is not null
       and (new.recommendation, new.summary, new.metrics)
           is distinct from (old.recommendation, old.summary, old.metrics) then
        raise exception 'GUARDRAIL: memo % is decided; its content cannot change.', old.id;
    end if;

    return new;
end $$;

drop trigger if exists credit_memos_protect_decision on credit_memos;
create trigger credit_memos_protect_decision
    before insert or update on credit_memos
    for each row execute function protect_memo_decision();


-- ─────────────────────────────────────────────────────────────────────────────
-- 4. Lock loan_applications.status the same way
--    (the agent must never mark a loan approved/rejected)
-- ─────────────────────────────────────────────────────────────────────────────
create or replace function protect_application_status() returns trigger
language plpgsql as $$
begin
    if tg_op = 'INSERT' then
        if new.status <> 'pending' and not is_human_decision() then
            raise exception 'GUARDRAIL: a new application must start as pending.';
        end if;
        return new;
    end if;

    if new.status is distinct from old.status and not is_human_decision() then
        raise exception 'GUARDRAIL: application status can only be changed by a human underwriter (decide.py).';
    end if;
    return new;
end $$;

drop trigger if exists loan_applications_protect_status on loan_applications;
create trigger loan_applications_protect_status
    before insert or update on loan_applications
    for each row execute function protect_application_status();
