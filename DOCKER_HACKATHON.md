# Docker Quick Start (Hackathon)

## 1) Prerequisites
- Docker Desktop installed
- A valid `.env` file in this folder containing at least `OPENAI_API_KEY`

## 2) Build and start
Run from project root:

```bash
docker compose up --build -d
```

App URL:
- http://localhost:8000
- NIS2 UI: http://localhost:8000/nis2-gap

## 3) See logs
```bash
docker compose logs -f lawai2
```

## 4) Stop
```bash
docker compose down
```

## 5) If Neo4j runs on your host machine
Inside Docker, `localhost` points to the container, not your PC.
Use in `.env`:

```env
NEO4J_URI=neo4j://host.docker.internal:7687
```

## What is persisted
`docker-compose.yml` mounts these paths so your data survives container rebuilds:
- `./chroma_data`
- `./lightrag_data`
- `./chunks_output`
- `./nis2_gap_data`
- `./data` (read-only)
- `./static` (read-only)
- `./EAK-Gap-Analysis-Tool-FINAL (1).xlsx` (read-only)
