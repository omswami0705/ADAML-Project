# Final architecture

These editable Mermaid diagrams describe the current implementation. DSPM proxy training produces an experimental artifact.

## System

```mermaid
flowchart LR
  Electron --> FastAPI --> LangGraph --> LocalML
  FastAPI --> SQLite
  FastAPI --> Ollama
```

## Agents

```mermaid
flowchart LR
  Requirements --> Resources --> Dataset --> Engineering --> Selection --> Training --> Evaluation --> Development
```

## LangGraph

```mermaid
flowchart LR
  Checkpoint --> Agent --> Decision
  Decision -->|Needs input| Interrupt --> Checkpoint
  Decision -->|Continue| NextAgent
```

## Communication

```mermaid
flowchart LR
  Producer --> SharedState --> Consumer
  Producer --> Artifact --> Trace
```

## Acquisition

```mermaid
flowchart LR
  Requirements --> ProviderSearch --> Rank --> UserApproval --> ManagedCSV --> Profile
```

## DSPM training

```mermaid
flowchart LR
  Catalog --> Pairs --> Features --> Split --> ProxyTraining --> ExperimentalRegistry
```

## DSPM inference

```mermaid
flowchart LR
  Requirements --> Features --> Model --> Score
  Metadata --> Features
  Nomic --> Features
```

## TreeSHAP

```mermaid
flowchart LR
  EncodedFeatures --> TreeEnsemble --> Contributions --> Display
  BaseValue --> Display
```

## Ollama

```mermaid
flowchart LR
  Agent --> ResourceGate --> LocalOllama
  LocalOllama --> ApprovedModels
```

## ML training

```mermaid
flowchart LR
  CSV --> Split --> FoldPreprocessing --> CandidateFit --> Refit --> HeldOutEvaluation
```

## Desktop communication

```mermaid
flowchart LR
  Renderer --> Preload --> ElectronIPC --> REST
  FastAPI --> InspectionSocket --> Renderer
```

## Generation

```mermaid
flowchart LR
  CompletedRun --> ExportOptions --> RuntimeAndTemplates --> Validation
```

## Lineage

```mermaid
flowchart LR
  Workflow --> TrainingRun --> SelectedModel --> ExportManifest --> Archive
```

## ZIP export

```mermaid
flowchart LR
  Staging --> Manifest --> ZIP --> CRCCheck --> Publish --> SaveDialog
```
