package masking

import (
	"encoding/json"
	"strings"
)

// Only descend into tool payloads. Keys can be sensitive too: never include
// user-supplied keys in the paths used for logging. Keep IDs and schemas intact.
type fieldCollector func(string, string, func(string))

func collectToolValue(path string, value any, set func(string), collect fieldCollector) {
	switch v := value.(type) {
	case string:
		collect(path, v, set)
	case []any:
		for i, child := range v {
			collectToolValue(path, child, func(out string) { v[i] = out }, collect)
		}
	case map[string]any:
		for k, child := range v {
			collectToolValue(path, child, func(out string) { v[k] = out }, collect)
		}
	}
}

// Defer serialization until the request is marshaled, after all setters ran.
type toolArguments struct{ value any }

func (a *toolArguments) MarshalJSON() ([]byte, error) {
	raw, err := json.Marshal(a.value)
	if err != nil {
		return nil, err
	}
	return json.Marshal(string(raw))
}

func collectToolField(path string, obj map[string]any, key string, collect fieldCollector) {
	value := obj[key]
	path += "." + key
	// OpenAI wraps arguments in a second JSON encoding. Match decoded values
	// (including quotes and newlines), and only rewrite changed arguments.
	if raw, ok := value.(string); ok && key == "arguments" && json.Valid([]byte(raw)) {
		inner := new(toolArguments)
		dec := json.NewDecoder(strings.NewReader(raw))
		dec.UseNumber()
		if dec.Decode(&inner.value) == nil {
			collectToolValue(path, inner.value, func(out string) { inner.value = out }, func(p, s string, set func(string)) {
				collect(p, s, func(out string) { set(out); obj[key] = inner })
			})
			return
		}
	}
	collectToolValue(path, value, func(out string) { obj[key] = out }, collect)
}

func isToolPath(path string) bool {
	_, key, _ := strings.Cut(path, ".")
	switch key[strings.LastIndexByte(key, '.')+1:] {
	case "input", "arguments", "output", "args", "response":
		return true
	}
	return strings.Contains(path, ".tool_result.")
}

// Index a snapshot by short prefixes so large tool outputs don't require a
// full scan per vault entry. Do not retain the snapshot after this request.
func (v *Vault) toolIndex() map[string][]VaultMapping {
	v.mu.RLock()
	defer v.mu.RUnlock()
	index := make(map[string][]VaultMapping, len(v.order))
	for _, ph := range v.order {
		original := v.toOriginal[ph]
		if original == "" {
			continue
		}
		prefix := original[:min(4, len(original))]
		index[prefix] = append(index[prefix], VaultMapping{Original: original, Label: extractLabel(ph)})
	}
	return index
}

// An original restored for local tool execution need not match its original
// detector in a new context. Reuse its vault label even on the second hook.
func (v *Vault) knownToolSpans(fields []requestTextField) [][]Span {
	var result [][]Span
	var index map[string][]VaultMapping
	for i, field := range fields {
		if !isToolPath(field.path) {
			continue
		}
		if index == nil {
			index = v.toolIndex()
			if len(index) == 0 {
				return nil
			}
			result = make([][]Span, len(fields))
		}
		text := field.value
		placeholders := placeholderLooseRe.FindAllStringIndex(text, -1)
		for start := 0; start < len(text); start++ {
			if len(placeholders) > 0 && start == placeholders[0][0] {
				start = placeholders[0][1] - 1
				placeholders = placeholders[1:]
				continue
			}
			for n := min(4, len(text)-start); n > 0; n-- {
				for _, m := range index[text[start:start+n]] {
					if strings.HasPrefix(text[start:], m.Original) {
						result[i] = append(result[i], Span{Start: start, End: start + len(m.Original), Label: m.Label, Source: "vault", Priority: 10000})
					}
				}
			}
		}
	}
	return result
}
