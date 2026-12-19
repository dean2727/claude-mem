
import express, { Request, Response } from 'express';
import { BaseRouteHandler } from '../BaseRouteHandler.js';
import { ChromaMcpManager } from '../../../sync/ChromaMcpManager.js';
import type { QdrantSync } from '../../../sync/QdrantSync.js';
import { SettingsDefaultsManager } from '../../../../shared/SettingsDefaultsManager.js';
import { USER_SETTINGS_PATH } from '../../../../shared/paths.js';

export class ChromaRoutes extends BaseRouteHandler {
  constructor(private qdrant: () => QdrantSync | null = () => null) { super(); }

  setupRoutes(app: express.Application): void {
    app.get(['/api/chroma/status', '/api/vector/status', '/api/qdrant/status'], this.handleGetStatus.bind(this));
  }

  private handleGetStatus = this.wrapHandler(async (req: Request, res: Response): Promise<void> => {
    const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);
    const chromaEnabled = settings.CLAUDE_MEM_CHROMA_ENABLED !== 'false';

    const deepRaw = req.query.deep;
    const deepEnabled =
      deepRaw !== undefined &&
      deepRaw !== 'false' &&
      deepRaw !== '0';

    const usingQdrant = settings.CLAUDE_MEM_VECTOR_BACKEND === 'qdrant';
    if (usingQdrant && req.path !== '/api/chroma/status') {
      const client = this.qdrant();
      try {
        if (!client) throw new Error('Not initialized');
        res.json(await client.status(deepEnabled));
      } catch {
        res.status(503).json({ backend: 'qdrant', status: 'unhealthy', connected: false, deep: deepEnabled });
      }
      return;
    }
    if (usingQdrant || !chromaEnabled || req.path === '/api/qdrant/status') {
      res.json({
        status: 'disabled',
        connected: false,
        timestamp: new Date().toISOString(),
        details: 'Requested vector backend is disabled',
        deep: deepEnabled
      });
      return;
    }

    const chromaMcp = ChromaMcpManager.getInstance();
    const isHealthy = await chromaMcp.isHealthy();

    if (!deepEnabled) {
      res.json({
        status: isHealthy ? 'healthy' : 'unhealthy',
        connected: isHealthy,
        timestamp: new Date().toISOString(),
        details: isHealthy ? 'chroma-mcp is responding to tool calls' : 'chroma-mcp health check failed',
        deep: false
      });
      return;
    }

    const probe = await chromaMcp.probeSemanticSearch();
    const status = probe.ok ? 'healthy' : 'unhealthy';

    res.json({
      status,
      connected: isHealthy,
      timestamp: new Date().toISOString(),
      details: probe.ok
        ? 'chroma-mcp semantic search round-trip succeeded'
        : `chroma-mcp deep probe failed at stage '${probe.stage}'`,
      deep: true,
      probe
    });
  });
}
