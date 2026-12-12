package model

// Checkpoint is an adapter version of a principal. CreateCheckpoint runs one
// learning cycle: it trains a candidate on the principal's real data, measures
// it with the monitors and promotes it only when every guard holds and a task
// got significantly better; Status says what became of it.
//
// Validation tags: cre (run a learning cycle).
//
// Parameters:
//   - Principal: whose adapter it is.
//   - Model: the id of a loaded completion model; the cycle trains on its
//     checkpoint (create).
//   - Tools: tool definition files the tool tasks use (create).
//   - Rank, Epochs: the adapter rank and the training epochs (create; 0:
//     defaults).
//   - ID, Status, Active, Created, Gate: the version ("" when a cycle kept
//     the current one without a candidate), its state ("promoted",
//     "candidate", "rejected", "kept", "rolled-back"), whether it is the
//     active one, when it was made (unix ms) and the gate verdict with its
//     reasons.
type Checkpoint struct {
	ID        string   `json:"id,omitempty"`
	Principal string   `json:"principal" cre:"min1"`
	Model     string   `json:"model" cre:"min1"`
	Tools     []string `json:"tools,omitempty"`
	Rank      int      `json:"rank,omitempty" cre:"min0"`
	Epochs    int      `json:"epochs,omitempty" cre:"min0"`
	Status    string   `json:"status,omitempty"`
	Active    bool     `json:"active,omitempty"`
	Created   int64    `json:"created,omitempty"`
	Gate      string   `json:"gate,omitempty"`
}

// CheckpointFilter narrows ListCheckpoint.
//
// Validation tags: lst (list).
//
// Parameters:
//   - Principal: whose adapter versions to list.
type CheckpointFilter struct {
	Principal string `json:"principal" lst:"min1"`
}
