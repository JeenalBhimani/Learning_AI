-- Database schema for the SME Loan Underwriting Assistant (Supabase / Postgres)
-- Run this in the Supabase SQL Editor to recreate the database.

-- ============================================================
-- Day 3: RAG over policy docs
-- ============================================================

-- Step 1: turn on pgvector (run once)
create extension if not exists vector;

-- Step 2: table for policy chunks
create table if not exists policy_chunks (
  id          bigserial primary key,    -- unique ID, auto-filled
  source      text not null,            -- e.g. 04_red_flags.md
  heading     text,                     -- e.g. 4.1 Bounced EMIs
  content     text not null,            -- the policy text
  embedding   vector(768),              -- 768 numbers from Gemini (must match the model's output size)
  chunk_index int,                      -- chunk number within the file
  created_at  timestamptz default now() -- auto-filled save time
);
