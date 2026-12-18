import { Link } from "react-router-dom";
import { Button, Card, CardContent, EmptyState, PageContainer } from "../components/ui";

export function NotFoundPage() {
  return (
    <PageContainer>
      <Card>
        <CardContent>
          <EmptyState
            title="Page not found"
            description="The requested route does not exist in MaintenaAI."
            action={
              <Link to="/">
                <Button variant="primary" size="sm">
                  Back to Dashboard
                </Button>
              </Link>
            }
          />
        </CardContent>
      </Card>
    </PageContainer>
  );
}
