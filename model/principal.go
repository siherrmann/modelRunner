package model

// The member roles of Member.Role.
const (
	ROLE_READER = "reader" // reads the principal's content
	ROLE_WRITER = "writer" // and writes content into it
	ROLE_ADMIN  = "admin"  // and manages members, deletes, exports and rolls the principal back
)

// Principal is a scope of the endless memory: a person ("user:alice", there
// once the person writes) or a group ("group:acme", created explicitly). Get
// and List fill the members and the size.
//
// Validation tags: cre (create a group).
//
// Parameters:
//   - ID: "user:<name>" or "group:<name>"; on create the group name.
//   - Admin: the first admin of a new group (create).
//   - Members, Former: the members and the removed ones, whose contributions
//     stay attributed to them.
//   - Blocks, Tokens: what the principal's store holds.
type Principal struct {
	ID      string   `json:"id" cre:"min1"`
	Kind    string   `json:"kind,omitempty"`
	Admin   string   `json:"admin" cre:"min1"`
	Members []Member `json:"members,omitempty"`
	Former  []Member `json:"former,omitempty"`
	Blocks  int64    `json:"blocks"`
	Tokens  int64    `json:"tokens"`
}

// PrincipalFilter narrows ListPrincipal.
//
// Validation tags: lst (list).
//
// Parameters:
//   - User: only the principals this user belongs to ("" = all).
type PrincipalFilter struct {
	User string `json:"user,omitempty" lst:"-"`
}

// Member is one member of a group principal.
//
// Validation tags: cre (add the member), upd (change role or training flag).
//
// Parameters:
//   - Principal: the group.
//   - User: the person.
//   - Role: ROLE_READER, ROLE_WRITER or ROLE_ADMIN (create; "" on update keeps it).
//   - Train: whether the member's contributions may train the group adapter
//     (nil on update keeps it; create: true).
//   - ID, Added, Gone: the compact person id provenance records carry, and
//     when the member was added and removed (unix ms).
type Member struct {
	Principal string `json:"principal" cre:"min1" upd:"min1"`
	User      string `json:"user" cre:"min1" upd:"min1"`
	Role      string `json:"role" cre:"frmreader,writer,admin" upd:"max0 || frmreader,writer,admin"`
	Train     *bool  `json:"train,omitempty"`
	ID        uint32 `json:"id,omitempty"`
	Added     int64  `json:"added,omitempty"`
	Gone      int64  `json:"gone,omitempty"`
}

// MemberFilter narrows ListMember.
//
// Validation tags: lst (list).
//
// Parameters:
//   - Principal: the group.
type MemberFilter struct {
	Principal string `json:"principal" lst:"min1"`
}

// Audit is one entry of the audit log: a membership change, a rollback, a
// deletion.
type Audit struct {
	Time      int64  `json:"time"` // unix ms
	Actor     string `json:"actor"`
	Action    string `json:"action"`
	Principal string `json:"principal,omitempty"`
	Detail    string `json:"detail,omitempty"`
}

// AuditFilter narrows ListAudit.
//
// Validation tags: lst (list).
//
// Parameters:
//   - Principal: only the entries of this principal ("" = all).
type AuditFilter struct {
	Principal string `json:"principal,omitempty" lst:"-"`
}
