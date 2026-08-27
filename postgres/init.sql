CREATE TABLE IF NOT EXISTS processos_fila (
    id SERIAL PRIMARY KEY,
    process_num VARCHAR(100) NOT NULL UNIQUE,
    path_input_s3 VARCHAR(255) NOT NULL,
    path_output_s3 VARCHAR(255),
    status VARCHAR(30) DEFAULT 'PENDENTE',
    decision_type VARCHAR(30),
    tries INT DEFAULT 0,
    error_message TEXT,
    locked_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_processos_status ON processos_fila(status);
CREATE INDEX IF NOT EXISTS idx_processos_locked ON processos_fila(locked_at);