/* HyperNix Lab core: the C interface the front end calls.
 *
 * Every call is `hnxlab_call(lab, method, json_args)` and returns a JSON
 * string, {"ok": true, "result": ...} or {"ok": false, "error": "..."},
 * which the caller frees with hnxlab_free. Work that takes time (building
 * an engine, a download, loading a model, generating a reply, ingesting
 * documents) returns at once with a job id and reports through the event
 * sink: kind ("engine.log", "download.progress", "chat.token", ...) and a
 * JSON payload. The sink is called from the core's worker threads.
 *
 * Methods are listed by hnxlab_call(lab, "app.methods", "{}").
 */
#ifndef HNXLAB_LAB_API_H
#define HNXLAB_LAB_API_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hnxlab_handle hnxlab_handle;
typedef void (*hnxlab_event_fn)(void *ctx, const char *kind, const char *json);

/* data_dir: where settings, the database, engines and downloads live (NULL: the default). */
hnxlab_handle *hnxlab_open(const char *data_dir);
void hnxlab_close(hnxlab_handle *lab);
void hnxlab_set_event_sink(hnxlab_handle *lab, hnxlab_event_fn fn, void *ctx);
char *hnxlab_call(hnxlab_handle *lab, const char *method, const char *json_args);
void hnxlab_free(char *s);

#ifdef __cplusplus
}
#endif
#endif
