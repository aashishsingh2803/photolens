.PHONY: help setup start stop restart logs status clean test

help:
	@echo "Photo-Lens Management Commands"
	@echo ""
	@echo "  make setup     - Initial setup (create directories, .env)"
	@echo "  make start     - Start all services"
	@echo "  make stop      - Stop all services"
	@echo "  make restart   - Restart all services"
	@echo "  make logs      - Follow logs from all services"
	@echo "  make status    - Show status of all services"
	@echo "  make test      - Test the API endpoints"
	@echo "  make clean     - Stop and remove all containers and volumes"
	@echo ""

setup:
	@bash setup.sh

start:
	@bash start.sh

stop:
	@bash stop.sh

restart: stop start

logs:
	@docker-compose logs -f

status:
	@docker-compose ps

test:
	@bash test-api.sh

clean:
	@echo "⚠️  WARNING: This will delete all data!"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		docker-compose down -v; \
		rm -rf volumes/ data/*.db; \
		echo "✅ Cleanup complete"; \
	else \
		echo "Cancelled"; \
	fi

