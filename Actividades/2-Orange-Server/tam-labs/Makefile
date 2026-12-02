VERSION ?= 1.6.1
LDFLAGS = -s -w -X main.version=$(VERSION)
GOFLAGS = -trimpath

.PHONY: build arm64 run validate validate-series docker clean

build:
	cd src && go build $(GOFLAGS) -ldflags "$(LDFLAGS)" -o ../tam-labs .

arm64:
	cd src && GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build $(GOFLAGS) -ldflags "$(LDFLAGS)" -o ../tam-labs-arm64 .

run: build
	./tam-labs -addr 127.0.0.1:8003

validate:
	cd src && go run ./cmd/validate -assets assets -ref ../ref

validate-series:
	cd src && go run ./cmd/validateseries -assets assets/series -ref ../ref/series_ref.json

docker: arm64
	docker build -t tam-labs:$(VERSION) .

clean:
	rm -f tam-labs tam-labs-arm64
