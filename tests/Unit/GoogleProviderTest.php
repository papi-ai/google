<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

use PapiAI\Core\Contracts\EmbeddingProviderInterface;
use PapiAI\Core\Contracts\ImageProviderInterface;
use PapiAI\Core\Contracts\ProviderInterface;
use PapiAI\Core\EmbeddingResponse;
use PapiAI\Google\GoogleProvider;

/**
 * Test subclass that stubs HTTP methods for unit testing.
 */
class TestableGoogleProvider extends GoogleProvider
{
    public string $lastUrl = '';
    public array $lastPayload = [];
    public array $fakeResponse = [];
    public array $fakeEmbeddingResponse = [];
    public array $fakeStreamEvents = [];
    public string $fakeImageData = 'fake-image-binary-data';

    protected function request(string $url, array $payload): array
    {
        $this->lastUrl = $url;
        $this->lastPayload = $payload;

        return $this->fakeResponse;
    }

    protected function streamRequest(string $url, array $payload): Generator
    {
        $this->lastUrl = $url;
        $this->lastPayload = $payload;

        foreach ($this->fakeStreamEvents as $event) {
            yield $event;
        }
    }

    protected function embeddingRequest(array $payload, string $url): array
    {
        $this->lastUrl = $url;
        $this->lastPayload = $payload;

        return $this->fakeEmbeddingResponse;
    }

    protected function fetchImage(string $url): string|false
    {
        return $this->fakeImageData;
    }

    public function callThrowForStatusCode(int $httpCode, ?array $data): never
    {
        $this->throwForStatusCode($httpCode, $data);
    }

    public function callEventsIn(int $httpCode, string $body, string $transportError = ''): array
    {
        return iterator_to_array($this->eventsIn($httpCode, $transportError, $body), false);
    }
}

describe('GoogleProvider', function () {
    beforeEach(function () {
        $this->provider = new TestableGoogleProvider('test-api-key');
    });

    describe('construction', function () {
        it('implements ProviderInterface', function () {
            expect($this->provider)->toBeInstanceOf(ProviderInterface::class);
        });

        it('implements ImageProviderInterface', function () {
            expect($this->provider)->toBeInstanceOf(ImageProviderInterface::class);
        });

        it('implements EmbeddingProviderInterface', function () {
            expect($this->provider)->toBeInstanceOf(EmbeddingProviderInterface::class);
        });

        it('returns google as name', function () {
            expect($this->provider->getName())->toBe('google');
        });
    });

    describe('capabilities', function () {
        it('supports tools', function () {
            expect($this->provider->supportsTool())->toBeTrue();
        });

        it('supports vision', function () {
            expect($this->provider->supportsVision())->toBeTrue();
        });

        it('supports structured output', function () {
            expect($this->provider->supportsStructuredOutput())->toBeTrue();
        });

        it('supports image generation', function () {
            expect($this->provider->supportsImageGeneration())->toBeTrue();
        });

        it('supports image editing', function () {
            expect($this->provider->supportsImageEditing())->toBeTrue();
        });
    });

    describe('embed', function () {
        it('embeds a single string input', function () {
            $this->provider->fakeEmbeddingResponse = [
                'embedding' => [
                    'values' => [0.1, 0.2, 0.3],
                ],
            ];

            $response = $this->provider->embed('Hello world');

            expect($response)->toBeInstanceOf(EmbeddingResponse::class);
            expect($response->embeddings)->toBe([[0.1, 0.2, 0.3]]);
            expect($response->model)->toBe('gemini-embedding-2');
            expect($this->provider->lastUrl)->toContain(':embedContent');
            expect($this->provider->lastUrl)->toContain('gemini-embedding-2');
            expect($this->provider->lastPayload['model'])->toBe('models/gemini-embedding-2');
            expect($this->provider->lastPayload)->not->toHaveKey('outputDimensionality');
            expect($this->provider->lastPayload['content']['parts'][0]['text'])->toBe('Hello world');
        });

        it('embeds an array of inputs using batch endpoint', function () {
            $this->provider->fakeEmbeddingResponse = [
                'embeddings' => [
                    ['values' => [0.1, 0.2, 0.3]],
                    ['values' => [0.4, 0.5, 0.6]],
                ],
            ];

            $response = $this->provider->embed(['Hello', 'World']);

            expect($response)->toBeInstanceOf(EmbeddingResponse::class);
            expect($response->embeddings)->toBe([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]);
            expect($response->count())->toBe(2);
            expect($this->provider->lastUrl)->toContain(':batchEmbedContents');
            expect($this->provider->lastPayload['requests'])->toHaveCount(2);
            expect($this->provider->lastPayload['requests'][0]['content']['parts'][0]['text'])->toBe('Hello');
            expect($this->provider->lastPayload['requests'][1]['content']['parts'][0]['text'])->toBe('World');
        });

        it('uses custom model', function () {
            $this->provider->fakeEmbeddingResponse = [
                'embedding' => [
                    'values' => [0.1, 0.2],
                ],
            ];

            $response = $this->provider->embed('Test', ['model' => 'text-embedding-005']);

            expect($response->model)->toBe('text-embedding-005');
            expect($this->provider->lastUrl)->toContain('text-embedding-005');
            expect($this->provider->lastPayload['model'])->toBe('models/text-embedding-005');
        });

        it('passes dimensions as outputDimensionality, on each request of a batch too', function () {
            $this->provider->fakeEmbeddingResponse = ['embedding' => ['values' => [0.1]]];
            $this->provider->embed('Test', ['dimensions' => 768]);
            expect($this->provider->lastPayload['outputDimensionality'])->toBe(768);

            $this->provider->fakeEmbeddingResponse = ['embeddings' => [['values' => [0.1]], ['values' => [0.2]]]];
            $this->provider->embed(['a', 'b'], ['dimensions' => 768]);
            expect($this->provider->lastPayload['requests'][1]['outputDimensionality'])->toBe(768);
        });

        it('parses response with correct structure', function () {
            $this->provider->fakeEmbeddingResponse = [
                'embedding' => [
                    'values' => [0.1, 0.2, 0.3, 0.4],
                ],
            ];

            $response = $this->provider->embed('Test');

            expect($response->first())->toBe([0.1, 0.2, 0.3, 0.4]);
            expect($response->dimensions())->toBe(4);
            expect($response->count())->toBe(1);
        });
    });

    describe('error mapping', function () {
        beforeEach(function () {
            $this->wrongKey = ['error' => [
                'code' => 400,
                'message' => 'API key not valid. Please pass a valid API key.',
                'status' => 'INVALID_ARGUMENT',
                'details' => [['@type' => 'type.googleapis.com/google.rpc.ErrorInfo', 'reason' => 'API_KEY_INVALID', 'domain' => 'googleapis.com']],
            ]];
        });

        it('reports a wrong key as an authentication failure, though Google answers 400 in a list', function () {
            try {
                $this->provider->callThrowForStatusCode(400, [$this->wrongKey]);
            } catch (PapiAI\Core\Exception\AuthenticationException $rejected) {
            }

            expect($rejected->statusCode)->toBe(400);
            expect($rejected->responseBody['error']['message'])->toBe('API key not valid. Please pass a valid API key.');
        });

        it('reports a wrong key the same way when the error is not wrapped in a list', function () {
            expect(fn () => $this->provider->callThrowForStatusCode(400, $this->wrongKey))
                ->toThrow(PapiAI\Core\Exception\AuthenticationException::class);
        });

        it('reports an unauthenticated or key-blocked request as an authentication failure', function (int $httpCode, array $error) {
            expect(fn () => $this->provider->callThrowForStatusCode($httpCode, [['error' => $error]]))
                ->toThrow(PapiAI\Core\Exception\AuthenticationException::class);
        })->with([
            'status UNAUTHENTICATED' => [401, ['message' => 'Request had invalid authentication credentials.', 'status' => 'UNAUTHENTICATED']],
            'a key barred from the API' => [403, ['message' => 'Requests to this API are blocked.', 'status' => 'PERMISSION_DENIED', 'details' => [['reason' => 'API_KEY_SERVICE_BLOCKED']]]],
        ]);

        it('gives Google\'s own message for any other error that arrives in a list', function () {
            $body = [['error' => ['code' => 400, 'message' => 'Invalid JSON payload received.', 'status' => 'INVALID_ARGUMENT']]];

            expect(fn () => $this->provider->callThrowForStatusCode(400, $body))
                ->toThrow(PapiAI\Core\Exception\ProviderException::class, 'Google API error (400): Invalid JSON payload received.');
        });

        it('does not take a permission error about something else for a bad key', function () {
            $body = ['error' => ['code' => 403, 'message' => 'The caller does not have permission.', 'status' => 'PERMISSION_DENIED']];

            try {
                $this->provider->callThrowForStatusCode(403, $body);
            } catch (PapiAI\Core\Exception\ProviderException $refused) {
            }

            expect($refused)->not->toBeInstanceOf(PapiAI\Core\Exception\AuthenticationException::class);
            expect($refused->getMessage())->toBe('Google API error (403): The caller does not have permission.');
        });

        it('reports a rate limit that arrives in a list', function () {
            expect(fn () => $this->provider->callThrowForStatusCode(429, [['error' => ['message' => 'Quota exceeded']]]))
                ->toThrow(PapiAI\Core\Exception\RateLimitException::class);
        });

        it('throws for a streamed request the API refused, where it used to yield nothing', function () {
            expect(fn () => $this->provider->callEventsIn(400, json_encode([$this->wrongKey])))
                ->toThrow(PapiAI\Core\Exception\AuthenticationException::class);
            expect(fn () => $this->provider->callEventsIn(503, 'upstream connect error'))
                ->toThrow(PapiAI\Core\Exception\ProviderException::class, 'Google API error (503): Unknown error');
        });

        it('throws when a streamed request never reached the API', function () {
            expect(fn () => $this->provider->callEventsIn(0, '', 'Could not resolve host'))
                ->toThrow(RuntimeException::class, 'Google API request failed: Could not resolve host');
        });

        it('reads the events of a stream that was accepted', function () {
            $body = "event: content.delta\ndata: {\"text\":\"Hel\"}\n\ndata: {\"text\":\"lo\"}\n\ndata: not json\n";

            expect($this->provider->callEventsIn(200, $body))->toBe([['text' => 'Hel'], ['text' => 'lo']]);
        });

        it('throws AuthenticationException for 401', function () {
            expect(fn () => $this->provider->callThrowForStatusCode(401, ['error' => ['message' => 'Invalid API key']]))
                ->toThrow(PapiAI\Core\Exception\AuthenticationException::class);
        });

        it('throws RateLimitException for 429', function () {
            expect(fn () => $this->provider->callThrowForStatusCode(429, ['error' => ['message' => 'Rate limit exceeded']]))
                ->toThrow(PapiAI\Core\Exception\RateLimitException::class);
        });

        it('throws ProviderException for 500', function () {
            expect(fn () => $this->provider->callThrowForStatusCode(500, ['error' => ['message' => 'Internal server error']]))
                ->toThrow(PapiAI\Core\Exception\ProviderException::class);
        });

        it('throws ProviderException when data is null', function () {
            expect(fn () => $this->provider->callThrowForStatusCode(500, null))
                ->toThrow(PapiAI\Core\Exception\ProviderException::class);
        });
    });

    describe('generateImageToFile', function () {
        it('saves generated image to file', function () {
            $this->provider->fakeResponse = [
                'status' => 'completed',
                'steps' => [['type' => 'model_output', 'content' => [
                    ['type' => 'image', 'mime_type' => 'image/png', 'data' => base64_encode('fake-png-data')],
                ]]],
                'usage' => [],
            ];

            $tmpFile = tempnam(sys_get_temp_dir(), 'papi_test_');

            try {
                $path = $this->provider->generateImageToFile('A cat', $tmpFile);
                expect($path)->toBe($tmpFile);
                expect(file_get_contents($tmpFile))->toBe('fake-png-data');
            } finally {
                @unlink($tmpFile);
            }
        });

        it('throws when no images generated', function () {
            $this->provider->fakeResponse = ['status' => 'completed', 'steps' => [], 'usage' => []];

            expect(fn () => $this->provider->generateImageToFile('A cat', '/tmp/test.png'))
                ->toThrow(RuntimeException::class, 'No images generated');
        });
    });
});
