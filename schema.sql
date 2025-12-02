-- Run this in your Supabase SQL Editor to create the tables

-- Table to store the initial user request and the generated article ideas
CREATE TABLE IF NOT EXISTS project_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    topic TEXT NOT NULL,
    generated_ideas JSONB, -- Stores the final list of article ideas
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc', now())
);

-- Table to store the raw scraped data for RAG (Retrieval Augmented Generation) context
CREATE TABLE IF NOT EXISTS scraped_data (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id UUID REFERENCES project_requests(id),
    keyword TEXT NOT NULL,
    url TEXT NOT NULL,
    content TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc', now())
);

-- Index for faster lookups by request
CREATE INDEX idx_scraped_data_request ON scraped_data(request_id);
