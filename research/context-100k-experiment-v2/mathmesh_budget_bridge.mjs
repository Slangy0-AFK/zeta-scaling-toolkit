import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import path from 'node:path';

const root = process.env.MATHMESH_SOURCE;
if (!root || !process.env.DATABASE_URL || !process.env.HARNESS_SIGNING_SECRET) {
  throw new Error('MATHMESH_SOURCE, DATABASE_URL and HARNESS_SIGNING_SECRET are required');
}
const load = (name) => import(pathToFileURL(path.join(root, name)).href);
const { pool, initializeDatabase } = await load('server/db.js');
const { createAppClientFromRequest } = await load('server/runtime.js');
const { consumeTicket } = await load('governor/shared/admission.ts');
const { loadPolicy } = await load('governor/shared/harnessPolicy.ts');
const { reserveTokens, reconcileTokens, refundTokens } = await load(
  'governor/shared/tokenLedger.ts',
);
const { appendAudit, verifyChain } = await load('governor/shared/auditChain.ts');

try {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const request = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  if (
    typeof request.agentId !== 'string' || !request.agentId ||
    typeof request.action !== 'string' || !request.action ||
    typeof request.runId !== 'string' || !request.runId
  ) {
    throw new Error('agentId, action and runId are required');
  }
  await initializeDatabase();
  const svc = createAppClientFromRequest(new Request('http://127.0.0.1/')).asServiceRole;
  let result;
  if (request.operation === 'snapshot') {
    if (!/^[0-9a-f]{32}$/.test(request.runId)) {
      throw new Error('snapshot runId must be a lowercase experiment UUID');
    }
    const client = await pool.connect();
    try {
      await client.query('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY');
      const allAudits = await client.query(
        "SELECT id, data FROM app_records WHERE entity = 'AuditLog' ORDER BY (data->>'seq')::numeric DESC, id ASC",
      );
      const chainRows = allAudits.rows.map((row) => ({ ...row.data, id: row.id }));
      const chain = await verifyChain(
        { entities: { AuditLog: { list: async () => chainRows } } }, chainRows.length,
      );
      const rows = await client.query(
        `SELECT entity, id, data FROM app_records
         WHERE entity = ANY($1::text[]) AND data->>'agent_id' = $2
           AND left(data->>'session_nonce', length($3)) = $3
         ORDER BY created_at ASC, id ASC`,
        [['AdmissionTicket', 'TokenSpend', 'AuditLog'], request.agentId, `${request.runId}:`],
      );
      await client.query('COMMIT');
      result = {
        chain,
        records: rows.rows.map(({ entity, id, data }) => {
          const common = {
            entity, id, session: data.session_nonce, action: data.action,
          };
          if (entity === 'AdmissionTicket') {
            return {
              ...common, consumed: data.consumed, rejected: data.rejected,
              ticket_sha256: typeof data.ticket === 'string'
                ? createHash('sha256').update(data.ticket).digest('hex') : null,
            };
          }
          if (entity === 'TokenSpend') {
            return {
              ...common, phase: data.phase, tokens_in: data.tokens_in,
              tokens_out: data.tokens_out, tokens_total: data.tokens_total,
              usage_source: data.usage_source,
            };
          }
          return {
            ...common, event_type: data.event_type, row_hash: data.row_hash,
            seq: data.seq, server_enforced: data.server_enforced,
          };
        }),
      };
    } catch (error) {
      await client.query('ROLLBACK');
      throw error;
    } finally {
      client.release();
    }
  } else if (request.operation === 'reserve') {
    if (
      typeof request.ticket !== 'string' || typeof request.prompt !== 'string' ||
      !Number.isSafeInteger(request.expectedOutputChars) || request.expectedOutputChars < 1 ||
      (request.minimumInputTokens !== undefined &&
        (!Number.isSafeInteger(request.minimumInputTokens) || request.minimumInputTokens < 0))
    ) {
      throw new Error('ticket, prompt and positive expectedOutputChars are required');
    }
    const tickets = await svc.entities.AdmissionTicket.filter(
      { ticket: request.ticket }, '-created_date', 2,
    );
    if (tickets.length !== 1 || tickets[0].session_nonce !== request.runId) {
      throw new Error('Admission ticket is not bound to the requested session');
    }
    const ticket = await consumeTicket(svc, {
      ticket: request.ticket, agentId: request.agentId,
      action: request.action, sessionNonce: request.runId,
      consumedBy: 'zeta-local-inference',
    });
    if (!ticket.ok) throw new Error(`Admission ticket rejected: ${ticket.reason}`);
    const policy = await loadPolicy(svc);
    if (
      !policy.enforce_token_budget || !policy.require_agent_key || !policy.require_grounding ||
      policy.max_tokens_per_request > 6000 || policy.kill_all
    ) {
      throw new Error('MathMesh policy does not permit enforced local inference');
    }
    result = await reserveTokens(svc, policy, {
      agentId: request.agentId, action: request.action, sessionNonce: request.runId,
      promptText: request.prompt, expectedOutputChars: request.expectedOutputChars,
      minimumInputTokens: request.minimumInputTokens,
      purpose: 'zeta_local_inference',
    });
    await appendAudit(svc, {
      event_type: result.allowed ? 'TOKEN_RESERVED' : 'TOKEN_BUDGET_EXCEEDED',
      agent_id: request.agentId, session_nonce: request.runId, action: request.action,
      gate: 'Token Budget', details: result.reason, tokens_total: result.requested,
      server_enforced: true,
    });
  } else if (request.operation === 'settle' || request.operation === 'refund') {
    if (typeof request.reservationId !== 'string' || !request.reservationId) {
      throw new Error('reservationId is required');
    }
    const rows = await svc.entities.TokenSpend.filter({ id: request.reservationId }, '-created_date', 1);
    const row = rows[0];
    if (
      !row || row.agent_id !== request.agentId || row.action !== request.action ||
      row.session_nonce !== request.runId || row.phase !== 'reserved'
    ) {
      throw new Error('reservation does not match the active run and action');
    }
    if (request.operation === 'refund') {
      await refundTokens(svc, request.reservationId, 'local inference failed');
      result = { refunded: true };
    } else {
      if (typeof request.prompt !== 'string' || typeof request.answer !== 'string') {
        throw new Error('prompt and answer are required');
      }
      if (request.conservativeUsage !== undefined) {
        const usage = request.conservativeUsage;
        if (
          !usage || !Number.isSafeInteger(usage.input) || !Number.isSafeInteger(usage.output) ||
          usage.input < row.tokens_in || usage.output < 0 ||
          usage.input + usage.output > row.tokens_total
        ) {
          throw new Error('conservative usage must respect the reserved input and total');
        }
      }
      result = await reconcileTokens(svc, request.reservationId, {
        promptText: request.prompt, responseText: request.answer,
        conservativeUsage: request.conservativeUsage,
      });
    }
    await appendAudit(svc, {
      event_type: request.operation === 'refund' ? 'TOKEN_REFUNDED' : 'TOKEN_RECONCILED',
      agent_id: request.agentId, session_nonce: request.runId, action: request.action,
      gate: 'Token Budget', details: request.operation, server_enforced: true,
    });
  } else {
    throw new Error('unsupported budget operation');
  }
  console.log(JSON.stringify(result));
} finally {
  await pool.end();
}
