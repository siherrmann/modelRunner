package modelrunner

import (
	"context"
	"io"

	"github.com/siherrmann/modelrunner/model"
)

// API is what modelrunner does: load models and run them, train adapters and
// tabular models, and administer the endless memory. *ModelRunner implements
// it. Per resource the methods are in the order Create, Update, Delete, Get,
// List, then the resource's own verbs; a method that runs a model names it by
// the id CreateModel gave it.
type API interface {
	// Model: a loaded checkpoint.
	CreateModel(ctx context.Context, m *model.Model) (*model.Model, error)
	UpdateModel(ctx context.Context, m *model.Model) (*model.Model, error)
	DeleteModel(ctx context.Context, id string) error
	GetModel(ctx context.Context, id string) (*model.Model, error)
	ListModel(ctx context.Context, filter model.ModelFilter) ([]model.Model, error)
	CountToken(ctx context.Context, id, text string) (int, error)

	// Results of running a model.
	CreateCompletion(ctx context.Context, c *model.CompletionSet, emit func(model.Token)) (*model.CompletionSet, error)
	CreateImage(ctx context.Context, i *model.Image, emit func(model.ImageStep)) (*model.Image, error)
	CreateTranscription(ctx context.Context, t *model.Transcription, emit func(model.Token)) (*model.Transcription, error)
	CreateSpeech(ctx context.Context, s *model.Speech, emit func(model.AudioChunk)) (*model.Speech, error)
	ListVoice(ctx context.Context, filter model.VoiceFilter) ([]model.Voice, error)
	CreateEmbedding(ctx context.Context, e *model.EmbeddingSet) (*model.EmbeddingSet, error)
	CreateRanking(ctx context.Context, r *model.Ranking) (*model.Ranking, error)
	CreateClassification(ctx context.Context, c *model.Classification) (*model.Classification, error)
	CreateExtraction(ctx context.Context, e *model.ExtractionSet) (*model.ExtractionSet, error)
	CreateSegmentation(ctx context.Context, s *model.Segmentation) (*model.Segmentation, error)
	CreatePrediction(ctx context.Context, p *model.Prediction) (*model.Prediction, error)
	CreateChoice(ctx context.Context, c *model.ChoiceSet) (*model.ChoiceSet, error)

	// Training.
	CreateAdapter(ctx context.Context, a *model.Adapter) (*model.Adapter, error)
	GetAdapter(ctx context.Context, path string) (*model.Adapter, error)
	EvaluateAdapter(ctx context.Context, a *model.Adapter) (*model.Adapter, error)
	LearnAdapter(ctx context.Context, modelID string, fresh, replay, holdout []model.TrainExample, o model.LearnOptions) (model.LearnReport, error)
	BenchAdapter(ctx context.Context, modelID string, o model.BenchOptions) (model.BenchResult, error)
	CreatePredictor(ctx context.Context, p *model.Predictor) (*model.Predictor, error)
	GetPredictor(ctx context.Context, path string) (*model.Predictor, error)
	EvaluatePredictor(ctx context.Context, modelID string, ds model.TabularDataset) (float64, error)

	// The endless memory (Options.MemoryDir).
	CreatePrincipal(ctx context.Context, p *model.Principal) (*model.Principal, error)
	DeletePrincipal(ctx context.Context, id string) error
	GetPrincipal(ctx context.Context, id string) (*model.Principal, error)
	ListPrincipal(ctx context.Context, filter model.PrincipalFilter) ([]model.Principal, error)
	ExportPrincipal(ctx context.Context, id string, w io.Writer) error

	CreateMember(ctx context.Context, m *model.Member) (*model.Member, error)
	UpdateMember(ctx context.Context, m *model.Member) (*model.Member, error)
	DeleteMember(ctx context.Context, principal, user string) error
	ListMember(ctx context.Context, filter model.MemberFilter) ([]model.Member, error)

	DeleteConversation(ctx context.Context, user string) error
	ListAudit(ctx context.Context, filter model.AuditFilter) ([]model.Audit, error)

	CreateRollback(ctx context.Context, r *model.Rollback) (*model.Rollback, error)
	ListRollback(ctx context.Context, filter model.RollbackFilter) ([]model.Rollback, error)
	ResumeRollback(ctx context.Context) error

	CreateOutcome(ctx context.Context, o *model.Outcome) (*model.Outcome, error)
	ListOutcome(ctx context.Context, filter model.OutcomeFilter) ([]model.Outcome, error)
	JudgeOutcome(ctx context.Context, principal string, seq uint64, good bool) error

	CreateCheckpoint(ctx context.Context, c *model.Checkpoint) (*model.Checkpoint, error)
	GetCheckpoint(ctx context.Context, principal, id string) (*model.Checkpoint, error)
	ListCheckpoint(ctx context.Context, filter model.CheckpointFilter) ([]model.Checkpoint, error)
	ActivateCheckpoint(ctx context.Context, principal, id string) error
	RollbackCheckpoint(ctx context.Context, principal string) (*model.Checkpoint, error)

	GetMonitor(ctx context.Context, principal string) (*model.Monitor, error)
	RunMonitor(ctx context.Context, principal string, o model.MonitorOptions) (*model.Monitor, error)
	FreezeMonitor(ctx context.Context, principal string, o model.FreezeOptions) (*model.Monitor, error)

	GetStat(ctx context.Context, user string, o model.StatOptions) (*model.Stat, error)
	EvaluateMemory(ctx context.Context, e *model.MemoryEvaluation) (*model.MemoryEvaluation, error)

	Close(ctx context.Context) error
}
