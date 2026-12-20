<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Textarea } from '@ggml-org/llama-ui/ui/textarea';
	import { serverStore } from '#lib/stores/llama-server.svelte.ts';
	import { getJsonHeaders } from '#lib/utils/api-headers.ts';

	import { readFileAsDataUrl } from '#lib/utils/process-uploaded-files.ts';

	let images = $state<FileList>();
	let inputState = $state('');
	let instructions = $state('');
	let kind = $state('choice');
	let options = $state('');
	let levels = $derived(
		options
			.split('\n')
			.map((s) => s.trim())
			.filter(Boolean)
	);
	let pending = $state(false);
	let error = $state('');
	let verdict = $state('');
	let rows = $state<[string, number][]>([]);

	async function decide(event: SubmitEvent) {
		event.preventDefault();
		if (pending) return;
		pending = true;
		error = '';
		verdict = '';
		rows = [];
		try {
			const criteria =
				kind === 'choice'
					? Object.fromEntries(levels.map((label) => [label, label]))
					: kind === 'score'
						? levels
						: undefined;
			const request = {
				state: inputState,
				images: images?.length
					? await Promise.all(Array.from(images, readFileAsDataUrl))
					: undefined,
				loop_passes: serverStore.loopPasses || undefined,
				questions: { result: { type: kind, instructions, criteria } }
			};
			let response = await fetch('./v1/systemone', {
				method: 'POST',
				headers: getJsonHeaders(),
				body: JSON.stringify(request)
			});
			let body = await response.text();
			if (!body.trim() && response.status >= 500) {
				await new Promise((resolve) => setTimeout(resolve, 250));
				response = await fetch('./v1/systemone', {
					method: 'POST',
					headers: getJsonHeaders(),
					body: JSON.stringify(request)
				});
				body = await response.text();
			}
			let data: { answers?: { result?: Record<string, any> }; error?: { message?: string } };
			try {
				data = JSON.parse(body);
			} catch {
				throw new Error(
					body.trim() || `Decision server returned an empty response (HTTP ${response.status})`
				);
			}
			if (!response.ok) throw new Error(data.error?.message ?? response.statusText);
			const answer = data.answers?.result;
			if (!answer) throw new Error('Decision server returned no result');
			verdict =
				answer.choice ??
				(answer.type === 'score'
					? 'Score ' + answer.score.toFixed(3)
					: 'Yes ' + (answer.noul * 100).toFixed(2) + '%');
			rows = Object.entries<number>(answer.probabilities ?? {}).map(([key, p]) => [
				answer.legend?.[key] ?? key,
				p
			]);
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			pending = false;
		}
	}
</script>

<form class="mx-auto my-8 flex w-full max-w-2xl flex-col gap-5 text-sm" onsubmit={decide}>
	<label class="grid gap-2"
		>State
		<Textarea
			bind:value={inputState}
			placeholder="Text to evaluate"
			required={!images?.length}
			rows={5}
		/>
	</label>
	<label class="grid gap-2"
		>Images (optional)
		<input
			type="file"
			accept="image/png,image/jpeg,image/webp"
			multiple
			bind:files={images}
			disabled={pending}
		/>
	</label>
	<label class="grid gap-2"
		>Decision type
		<select bind:value={kind} class="rounded-md border bg-background p-2">
			<option value="choice">Choice</option>
			<option value="score">Score</option>
			<option value="noul">Yes / No</option>
		</select>
	</label>
	<label class="grid gap-2"
		>Instructions
		<Textarea
			bind:value={instructions}
			placeholder={kind === 'noul' ? 'Statement to verify' : 'What should the model decide?'}
			required
		/>
	</label>
	{#if kind !== 'noul'}
		<label class="grid gap-2">
			{kind === 'score' ? 'Levels from lowest to highest' : 'Choices'} (one per line)
			<Textarea bind:value={options} required rows={3} />
		</label>
	{/if}
	<Button
		disabled={pending ||
			(!inputState.trim() && !images?.length) ||
			!instructions.trim() ||
			(kind !== 'noul' && new Set(levels).size < 2)}
		type="submit"
	>
		{pending ? 'Evaluating...' : 'Run decision'}
	</Button>
	{#if error}<p class="text-destructive" role="alert">{error}</p>{/if}
	<section aria-live="polite" class="grid gap-3">
		{#if verdict}<h2 class="text-lg font-semibold">{verdict}</h2>{/if}
		{#each rows as [label, probability]}
			<div class="flex justify-between gap-2">
				<span class="break-all">{label}</span>
				<span class="tabular-nums">{(100 * probability).toFixed(2)}%</span>
			</div>
			<progress aria-label={label} class="w-full accent-primary" max="1" value={probability}
			></progress>
		{/each}
	</section>
</form>
