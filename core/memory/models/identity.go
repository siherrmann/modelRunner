package models

import (
	"errors"
)

// PrincipalKind distinguishes persons from groups.
type PrincipalKind string

const (
	KindPerson PrincipalKind = "person"
	KindGroup  PrincipalKind = "group"
)

// MemberRole is a member's role inside one principal.
type MemberRole string

const (
	MemberReader MemberRole = "reader" // reads the principal's content
	MemberWriter MemberRole = "writer" // + writes content (target of writes, ingest, share)
	MemberAdmin  MemberRole = "admin"  // + manages members, deletes/exports the principal, rolls it back
)

// Member is one member of a principal.
type Member struct {
	User  string     `json:"user"`
	Role  MemberRole `json:"role"`
	Train bool       `json:"train"` // this member's contributions may be used to train the principal's adapter
	ID    uint32     `json:"id"`    // compact person id (provenance records carry it)
	Added int64      `json:"added"` // unix ms
	Gone  int64      `json:"gone,omitempty"`
}

// PrincipalInfo is the persisted description of a principal.
type PrincipalInfo struct {
	ID      string        `json:"id"` // "user:alice" | "group:acme"
	Kind    PrincipalKind `json:"kind"`
	Created int64         `json:"created"`
	Members []Member      `json:"members"`
	Former  []Member      `json:"former,omitempty"` // removed members (their contributions stay attributed to their id)
}

// Errors of the principal layer.
var (
	ErrNoPrincipal = errors.New("scope: no such principal")
	ErrExists      = errors.New("scope: principal exists")
	ErrLastAdmin   = errors.New("scope: a principal keeps at least one admin")
	ErrBadID       = errors.New("scope: invalid principal id")
)

// AuditEntry is one line of audit.jsonl.
type AuditEntry struct {
	Time      int64  `json:"time"` // unix ms
	Actor     string `json:"actor"`
	Action    string `json:"action"`
	Principal string `json:"principal,omitempty"`
	Detail    string `json:"detail,omitempty"`
}

// Kind names a scope.
type Kind uint8

const (
	// Global is knowledge shared by all users.
	Global Kind = iota
	// User is one user's endless conversation stream (a personal principal).
	User
	// Group is the store of a group principal (an organisation or team several users co-use).
	Group
)

// Errors.
var (
	ErrDenied   = errors.New("scope: access denied")
	ErrQuota    = errors.New("scope: quota exceeded")
	ErrNoScope  = errors.New("scope: no such scope")
	ErrClosed   = errors.New("scope: closed")
	ErrNotAppro = errors.New("scope: promotion not approved")
)

// Principal is the authenticated identity of a request.
type Principal struct {
	User string // user id; "" = anonymous (global read only)
	// Acting lists the GROUP principals the request acts as (ids "group:x" or bare names), ordered from the most general to the most
	// specific; the user must be a member of each. The personal principal is always acting when User is set.
	Acting []string
	Groups []string // groups, matched against the global ACL
	Roles  []string // "global-writer" may ingest into the global scope; "admin" may delete/export users
}

const (
	RoleGlobalWriter = "global-writer"
	RoleAdmin        = "admin"
)

// Quota bounds one user's store (0 = unlimited; "infinite" context is bounded
// by the SSD the operator gives the user).
type Quota struct {
	MaxBlocks int64
	MaxBytes  int64
}

// Rank orders the roles (reader < writer < admin); 0 = unknown.
func (r MemberRole) Rank() int {
	switch r {
	case MemberReader:
		return 1
	case MemberWriter:
		return 2
	case MemberAdmin:
		return 3
	}
	return 0
}

// Valid reports whether r is a known role.
func (r MemberRole) Valid() bool { return r.Rank() > 0 }

// ActorName is the name recorded as the actor of a request.
func (p Principal) ActorName() string {
	switch {
	case p.User != "":
		return p.User
	case p.Has(RoleAdmin):
		return "(system admin)"
	}
	return "(anonymous)"
}

func (k Kind) String() string {
	return [...]string{"global", "user", "group"}[k]
}

// Has reports whether the principal carries the system role.
func (p Principal) Has(role string) bool {
	for _, r := range p.Roles {
		if r == role {
			return true
		}
	}
	return false
}
