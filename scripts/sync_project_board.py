"""Create/update the prepared GitHub milestone board using authenticated gh.

Run after granting the GitHub CLI Projects scope:
    gh auth refresh --hostname github.com --scopes project
    python scripts/sync_project_board.py

Draft project items avoid posting issues or assigning work to other people.
"""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'docs/project_board.json'
RECEIPT = ROOT / 'docs/project_board_receipt.json'


class GraphQLError(RuntimeError):
    pass


def graphql(query, **variables):
    completed = subprocess.run(['gh', 'api', 'graphql', '--input', '-'],
                               input=json.dumps({'query': query, 'variables': variables}),
                               text=True, capture_output=True)
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError('GitHub response was uncertain; inspect the project before retrying. ' + completed.stderr) from error
    if response.get('errors'):
        raise GraphQLError(json.dumps(response['errors']))
    if completed.returncode:
        raise RuntimeError(completed.stderr)
    return response['data']


def options(names):
    colors = ['BLUE', 'YELLOW', 'GREEN']
    return [dict(name=name, color=colors[index], description=name) for index, name in enumerate(names)]


def fields(project_id):
    return graphql('''query($id:ID!){node(id:$id){... on ProjectV2{fields(first:50){nodes{
        ... on ProjectV2SingleSelectField{id name options{id name}}
    }}}}}''', id=project_id)['node']['fields']['nodes']


def single_select(project_id, name, names):
    existing = next((field for field in fields(project_id) if field.get('name') == name), None)
    if existing:
        return existing
    return graphql('''mutation($input:CreateProjectV2FieldInput!){createProjectV2Field(input:$input){projectV2Field{
        ... on ProjectV2SingleSelectField{id name options{id name}}
    }}}''', input={'projectId': project_id, 'dataType': 'SINGLE_SELECT', 'name': name,
                  'singleSelectOptions': options(names)})['createProjectV2Field']['projectV2Field']


def main():
    manifest = json.loads(MANIFEST.read_text())
    owner, name = manifest['repository'].split('/')
    state = graphql('''query($owner:String!,$name:String!){viewer{id login} repository(owner:$owner,name:$name){
        id owner{id login} projectsV2(first:100){nodes{id title number url}}
    }}''', owner=owner, name=name)
    repository = state['repository']
    matches = [project for project in repository['projectsV2']['nodes'] if project['title'] == manifest['title']]
    if len(matches) > 1:
        raise RuntimeError('Multiple matching projects exist; inspect before choosing a target')
    created = False
    if RECEIPT.exists():
        project = json.loads(RECEIPT.read_text())
    elif matches:
        project = matches[0]
    else:
        mutation = '''mutation($input:CreateProjectV2Input!){createProjectV2(input:$input){projectV2{id title number url}}}'''
        try:
            project = graphql(mutation, input={'ownerId': repository['owner']['id'], 'title': manifest['title']})['createProjectV2']['projectV2']
        except GraphQLError as error:
            message = str(error).lower()
            if not any(term in message for term in ['forbidden', 'permission', 'member', 'not authorized']):
                raise
            print('Organization project creation is restricted; creating a repository-linked project owned by the authenticated user.')
            project = graphql(mutation, input={'ownerId': state['viewer']['id'], 'title': manifest['title']})['createProjectV2']['projectV2']
        created = True
        RECEIPT.write_text(json.dumps(project, indent=2) + '\n')
    project_id = project['id']
    if project_id not in {entry['id'] for entry in repository['projectsV2']['nodes']}:
        graphql('''mutation($input:LinkProjectV2ToRepositoryInput!){linkProjectV2ToRepository(input:$input){clientMutationId}}''',
                input={'projectId': project_id, 'repositoryId': repository['id']})
    months = ['September', 'October', 'November']
    status = next((field for field in fields(project_id) if field.get('name') == 'Status'), None)
    if created and status:
        graphql('''mutation($input:UpdateProjectV2FieldInput!){updateProjectV2Field(input:$input){clientMutationId}}''',
                input={'fieldId': status['id'], 'singleSelectOptions': options(months)})
        status = next(field for field in fields(project_id) if field.get('name') == 'Status')
    milestone = status if status and set(months).issubset({option['name'] for option in status['options']}) else single_select(project_id, 'Milestone', months)
    progress = single_select(project_id, 'Progress', ['Todo', 'In Progress', 'Done'])
    rows = graphql('''query($id:ID!){node(id:$id){... on ProjectV2{items(first:100){nodes{id content{... on DraftIssue{title}}}} views(first:30){nodes{id name layout}}}}}''', id=project_id)['node']
    existing = {row['content']['title']: row['id'] for row in rows['items']['nodes'] if (row.get('content') or {}).get('title')}
    item_ids = {}
    for task in manifest['items']:
        item_id = existing.get(task['title'])
        if not item_id:
            item_id = graphql('''mutation($input:AddProjectV2DraftIssueInput!){addProjectV2DraftIssue(input:$input){projectItem{id}}}''',
                              input={'projectId': project_id, 'title': task['title'], 'body': task['body']})['addProjectV2DraftIssue']['projectItem']['id']
        for field, value in [(milestone, task['milestone']), (progress, task['status'])]:
            option_id = next(option['id'] for option in field['options'] if option['name'] == value)
            graphql('''mutation($input:UpdateProjectV2ItemFieldValueInput!){updateProjectV2ItemFieldValue(input:$input){clientMutationId}}''',
                    input={'projectId': project_id, 'itemId': item_id, 'fieldId': field['id'], 'value': {'singleSelectOptionId': option_id}})
        item_ids[task['title']] = item_id
    if not any(view['name'] == 'Milestones' and view['layout'] == 'BOARD_LAYOUT' for view in rows['views']['nodes']):
        graphql('''mutation($input:CreateProjectV2ViewInput!){createProjectV2View(input:$input){projectV2View{id name layout}}}''',
                input={'projectId': project_id, 'name': 'Milestones', 'layout': 'BOARD_LAYOUT'})
    project.update({'items': item_ids, 'milestone_field': milestone['id'], 'progress_field': progress['id'],
                    'delivery_status': 'Presentation prepared; human review, rehearsal and live delivery remain'})
    RECEIPT.write_text(json.dumps(project, indent=2) + '\n')
    print('PROJECT_BOARD_READY:', project['url'])


if __name__ == '__main__':
    main()
