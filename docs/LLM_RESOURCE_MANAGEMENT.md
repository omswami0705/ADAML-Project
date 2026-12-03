# Resource management

An async gate serializes this backend's inference calls and blocks the existing backend training entrypoints while inference holds the gate. Inference checks backend training activity, available RAM, installed tags and loaded models. The SDK requests zero keep-alive for approved generative jobs. ADAML uses measured VRAM from Ollama only when supplied and supports CPU requests.

The coordination applies to this backend process. Other programs and standalone CLI jobs can use Ollama independently. Connection and generation have bounded timeouts and Ollama clients can cancel in-flight jobs. A timeout of a thread-backed deterministic tool bounds the caller wait.
